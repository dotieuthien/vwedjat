// SPDX-FileCopyrightText: Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat: a batch of slots, each with its own self-attention cache and
// position, and the cross-attention keys and values computed once per request.
//
// Pre-norm Transformer decoder: causal self-attention with grouped K/V heads and rotary
// positions, cross-attention to the encoder's frames, SwiGLU; queries and keys are normalized.
//
// A step reads every position of the caches and masks those a request does not have, so its
// graph depends on the number of slots only.
// TODO: read no further than the longest request of the batch

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::cohere_transcribe_2 {

namespace {

// graphs of the runner
constexpr uint64_t kCrossKey = 1, kStepKey = 2;

ggml_tensor * of_layer(ggml_context * ctx, ggml_tensor * t, uint32_t layer) {
    return ggml_view_1d(ctx, t, t->ne[0], size_t(layer) * t->nb[1]);
}

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), weight);
}

std::vector<KVGroupConfig> histories(const Params & p) {
    KVGroupConfig self, cross;
    self.name     = "self-attention";
    self.history  = KVHistory::Append;
    self.n_layers = p.dec_layers;
    self.n_heads  = p.dec_kv_heads;
    self.head_dim = p.dec_head_dim;
    self.capacity = p.max_length;
    cross          = self;
    cross.name     = "cross-attention";
    cross.history  = KVHistory::Static;
    cross.n_heads  = p.dec_heads;
    cross.capacity = p.max_encoder_frames();
    cross.block    = cross.capacity; // written whole, zeros past the end of a clip
    cross.v_layout = KVLayout::PositionFirst;
    return {self, cross};
}

} // namespace

DecoderWeights DecoderWeights::declare(ModelLoader & ml, const Params & p) {
    DecoderWeights w;
    const std::string pre = "transf_decoder._decoder.";
    const int64_t d = p.dec_embd, L = p.dec_layers, hd = p.dec_head_dim, dq = hd * p.dec_heads, dkv = hd * p.dec_kv_heads;
    const auto stacked = [&](const std::string & name, int64_t n) {
        std::vector<float> all;
        for (int64_t l = 0; l < L; ++l) {
            const std::vector<float> one = ml.read_host(pre + "layers." + std::to_string(l) + "." + name, {n});
            all.insert(all.end(), one.begin(), one.end());
        }
        return ml.computed(pre + "layers." + name, {n, L}, std::move(all));
    };
    w.embed = ml.require(pre + "embedding.token_embedding.weight", {d, p.vocab_size});
    for (int64_t l = 0; l < L; ++l) {
        const std::string n = pre + "layers." + std::to_string(l) + ".";
        DecoderLayerWeights Lw;
        Lw.q  = ml.require(n + "self_attention.q_proj.weight", {d, dq});
        Lw.k  = ml.require(n + "self_attention.k_proj.weight", {d, dkv});
        Lw.v  = ml.require(n + "self_attention.v_proj.weight", {d, dkv});
        Lw.o  = ml.require(n + "self_attention.o_proj.weight", {dq, d});
        Lw.xq = ml.require(n + "cross_attention.q_proj.weight", {d, dq});
        Lw.xk = ml.require(n + "cross_attention.k_proj.weight", {d, dq});
        Lw.xv = ml.require(n + "cross_attention.v_proj.weight", {d, dq});
        Lw.xo = ml.require(n + "cross_attention.o_proj.weight", {dq, d});
        Lw.ff.gate = ml.require(n + "ffn.gate_proj.weight", {d, p.dec_ff});
        Lw.ff.up   = ml.require(n + "ffn.up_proj.weight", {d, p.dec_ff});
        Lw.ff.down = ml.require(n + "ffn.down_proj.weight", {p.dec_ff, d});
        w.layers.push_back(Lw);
    }
    w.self_norm  = stacked("self_norm.weight", d);
    w.cross_norm = stacked("cross_norm.weight", d);
    w.ff_norm    = stacked("ffn_norm.weight", d);
    w.q_norm     = stacked("self_attention.q_norm.weight", hd);
    w.k_norm     = stacked("self_attention.k_norm.weight", hd);
    w.xq_norm    = stacked("cross_attention.q_norm.weight", hd);
    w.xk_norm    = stacked("cross_attention.k_norm.weight", hd);
    w.out_norm   = ml.computed(pre + "final_norm.f32", {d}, ml.read_host(pre + "final_norm.weight", {d}));
    return w;
}

CohereDecoderKVCachePool::CohereDecoderKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots)
    : KVCachePool("cohere-transcribe-2 decoder", device, max_slots, /*padding_slots =*/ 0, histories(p)) {}

Decoder::Decoder(const Shared & s, GraphRunner & gr, int max_slots) : s_(s), gr_(gr), kv_(s.p, s.device, max_slots) {}

void Decoder::begin(const std::vector<Source> & sources) {
    metrics::Span span("cross_kv");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t N = int64_t(sources.size()), d = p.dec_embd, hd = p.dec_head_dim, H = p.dec_heads, Te = p.max_encoder_frames();
    for (const Source & src : sources) {
        if (src.n_frames < 1 || src.n_frames > Te) {
            throw std::logic_error("cohere-transcribe-2: " + std::to_string(src.n_frames) + " encoder frames, a slot holds 1 to " +
                                   std::to_string(Te));
        }
    }

    // room for every tensor of the graph: ggml aborts past the limit
    ggml_context * ctx = gr_.begin(kCrossKey, 64 + 32 * size_t(p.dec_layers));
    ggml_tensor * enc   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, Te, N); // zeros past the end of each
    const KVWriteRows rows = kv_.write_rows(ctx, kv_.kCross, N, Te);
    ggml_set_input(enc);
    std::vector<ggml_tensor *> stores;
    std::vector<std::pair<std::string, ggml_tensor *>> traced;
    for (uint32_t l = 0; l < p.dec_layers; ++l) {
        const DecoderLayerWeights & Lw = w.layers[l];
        const auto heads = [&](ggml_tensor * weight) { return ggml_reshape_4d(ctx, ggml_mul_mat(ctx, weight, enc), hd, H, Te, N); };
        ggml_tensor * k = rms_norm(ctx, heads(Lw.xk), of_layer(ctx, w.xk_norm, l), p.dec_eps);
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));                            // [hd, Te, H, N]
        ggml_tensor * v = ggml_cont(ctx, ggml_permute(ctx, heads(Lw.xv), 1, 2, 0, 3));  // [Te, hd, H, N]
        if (trace) {
            for (ggml_tensor * t : {k, v}) ggml_set_output(t);
            traced.emplace_back("cross_k." + std::to_string(l), k);
            traced.emplace_back("cross_v." + std::to_string(l), v);
        }
        const KVPair stored = kv_.write(ctx, rows, int(l), {k, v});
        stores.push_back(stored.k);
        stores.push_back(stored.v);
    }
    ggml_cgraph * gf = gr_.graph(stores.front());
    for (ggml_tensor * t : stores) ggml_build_forward_expand(gf, t);
    gr_.alloc(gf);
    std::vector<float>   frames(size_t(d * Te * N), 0.0f);
    std::vector<int>     slots;
    for (int64_t i = 0; i < N; ++i) {
        const Source & src = sources[size_t(i)];
        std::copy_n(src.enc, size_t(src.n_frames) * size_t(d), frames.begin() + i * d * Te);
        kv_.reset(src.slot);
        slots.push_back(src.slot);
    }
    ggml_backend_tensor_set(enc, frames.data(), 0, ggml_nbytes(enc));
    kv_.set_rows(rows, slots);
    gr_.compute(gf);
    for (const Source & src : sources) kv_.commit(kv_.kCross, src.slot, src.n_frames);
    for (const auto & [name, t] : traced) {
        std::vector<float> & o = (*trace)[name];
        o.resize(size_t(ggml_nelements(t)));
        ggml_backend_tensor_get(t, o.data(), 0, ggml_nbytes(t));
    }
}

// n tokens of each of B slots
void Decoder::build(int64_t n, int64_t B) {
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t d = p.dec_embd, hd = p.dec_head_dim, H = p.dec_heads, KV = p.dec_kv_heads, rep = H / KV;
    const int64_t Tm = p.max_length, Te = p.max_encoder_frames(), nB = n * B;
    const float scale = 1.0f / std::sqrt(float(hd));

    ggml_context * ctx = gr_.begin(kStepKey, 64 + 128 * size_t(p.dec_layers));
    Graph g;
    g.n          = n;
    g.B          = B;
    g.tokens     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nB);
    g.pos        = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nB);
    g.self       = kv_.read_rows(ctx, kv_.kSelf, B, Tm);
    g.cross      = kv_.read_rows(ctx, kv_.kCross, B, Te);
    g.next       = kv_.write_rows(ctx, kv_.kSelf, B, n);
    g.self_mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Tm, n * rep, 1, B);
    g.cross_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Te, n, 1, B);
    for (ggml_tensor * t : {g.tokens, g.pos, g.self_mask, g.cross_mask}) ggml_set_input(t);

    ggml_tensor * x = ggml_get_rows(ctx, w.embed, g.tokens); // [d, nB]
    for (uint32_t l = 0; l < p.dec_layers; ++l) {
        const DecoderLayerWeights & Lw = w.layers[l];
        const auto row = [&](ggml_tensor * t) { return of_layer(ctx, t, l); };
        // the heads' outputs [hd, n, H, B] -> [H * hd, nB]
        const auto join = [&](ggml_tensor * t) { return ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, t, 0, 2, 1, 3)), H * hd, nB); };

        { // self-attention
            ggml_tensor * h = rms_norm(ctx, x, row(w.self_norm), p.dec_eps);
            const auto heads = [&](ggml_tensor * weight, int64_t count) { return ggml_reshape_3d(ctx, ggml_mul_mat(ctx, weight, h), hd, count, nB); };
            const auto rotate = [&](ggml_tensor * t, ggml_tensor * norm) {
                return ggml_rope_ext(ctx, rms_norm(ctx, t, row(norm), p.dec_eps), g.pos, nullptr, int(hd), GGML_ROPE_TYPE_NEOX, 0,
                                     p.dec_rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            };
            ggml_tensor * q = rotate(heads(Lw.q, H), w.q_norm), * k = rotate(heads(Lw.k, KV), w.k_norm), * v = heads(Lw.v, KV);
            // written first, then read back with the rest: the read takes the written tensor
            const KVPair all = kv_.read(ctx, g.self, kv_.write(ctx, g.next, int(l), {k, v}));
            k = all.k;                                                 // [hd, Tm, KV, B]
            v = ggml_cont(ctx, ggml_permute(ctx, all.v, 1, 0, 2, 3)); // [Tm, hd, KV, B]
            // The heads that share K and V are next to each other: their queries are more
            // queries of one K/V head.
            q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd, H, n, B), 0, 2, 1, 3));
            q = ggml_reshape_4d(ctx, q, hd, n * rep, KV, B);
            ggml_tensor * attn = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), g.self_mask, scale, 0.0f);
            h = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, v, attn), hd, n, H, B);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.o, join(h)));
        }
        { // cross-attention
            ggml_tensor * h = rms_norm(ctx, x, row(w.cross_norm), p.dec_eps);
            ggml_tensor * q = rms_norm(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, Lw.xq, h), hd, H, n, B), row(w.xq_norm), p.dec_eps);
            q = ggml_permute(ctx, q, 0, 2, 1, 3); // [hd, n, H, B]
            const KVPair src = kv_.read(ctx, g.cross, kv_.state(kv_.kCross, int(l)));
            ggml_tensor * attn = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, src.k, q), g.cross_mask, scale, 0.0f);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.xo, join(ggml_mul_mat(ctx, src.v, attn))));
        }
        ggml_tensor * h = rms_norm(ctx, x, row(w.ff_norm), p.dec_eps);
        h = ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, Lw.ff.gate, h)), ggml_mul_mat(ctx, Lw.ff.up, h));
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.ff.down, h));
    }
    if (n > 1) x = ggml_cont(ctx, ggml_view_2d(ctx, x, d, B, size_t(n) * x->nb[1], size_t(n - 1) * x->nb[1])); // the last tokens
    g.logits = ggml_mul_mat(ctx, w.embed, rms_norm(ctx, x, w.out_norm, p.dec_eps));
    g.best   = ggml_argmax(ctx, g.logits); // on the device: the logits are 64 KiB a slot, a token 4 bytes
    for (ggml_tensor * t : {g.logits, g.best}) ggml_set_output(t);
    g.gf = gr_.graph(g.best);
    gr_.alloc(g.gf);
    graph_ = g;
}

std::vector<int32_t> Decoder::forward(const std::vector<int> & slots, const std::vector<std::vector<int32_t>> & tokens,
                                      std::vector<float> * logits) {
    metrics::Span span("decoder");
    const Params & p = s_.p;
    const int64_t B = int64_t(slots.size()), KV = p.dec_kv_heads, rep = p.dec_heads / KV, Tm = p.max_length, Te = p.max_encoder_frames();
    if (slots.empty() || tokens.size() != slots.size() || tokens.front().empty()) {
        throw std::logic_error("cohere-transcribe-2: decoder step of " + std::to_string(slots.size()) + " slots and tokens for " +
                               std::to_string(tokens.size()));
    }
    const int64_t n = int64_t(tokens.front().size());
    for (size_t b = 0; b < slots.size(); ++b) {
        if (int64_t(tokens[b].size()) != n || kv_.length(kv_.kCross, slots[b]) == 0) {
            throw std::logic_error("cohere-transcribe-2: slot " + std::to_string(slots[b]) + " has no source, or another number of tokens");
        }
    }
    if (!graph_.gf || graph_.n != n || graph_.B != B) build(n, B);
    // Validate the append before using the new token positions as mask bounds.
    kv_.set_rows(graph_.next, slots);

    std::vector<int32_t> ids, pos;
    std::vector<float> self(size_t(Tm * n * rep * B), -INFINITY), cross(size_t(Te * n * B), -INFINITY);
    for (int64_t b = 0; b < B; ++b) {
        const int slot = slots[size_t(b)];
        const int64_t n_past = kv_.length(kv_.kSelf, slot), n_enc = kv_.length(kv_.kCross, slot);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t at = n_past + i;
            ids.push_back(tokens[size_t(b)][size_t(i)]);
            pos.push_back(int32_t(at));
            // each token sees itself and those before it
            for (int64_t r = 0; r < rep; ++r) std::fill_n(self.begin() + ((b * rep + r) * n + i) * Tm, at + 1, 0.0f);
            std::fill_n(cross.begin() + (b * n + i) * Te, n_enc, 0.0f);
        }
    }
    const auto set = [](ggml_tensor * t, const auto & data) { ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t)); };
    set(graph_.tokens, ids);
    set(graph_.pos, pos);
    kv_.set_rows(graph_.self, slots);
    kv_.set_rows(graph_.cross, slots);
    set(graph_.self_mask, self);
    set(graph_.cross_mask, cross);
    gr_.compute(graph_.gf);
    for (const int slot : slots) kv_.commit(kv_.kSelf, slot, n);
    std::vector<int32_t> best(static_cast<size_t>(B));
    ggml_backend_tensor_get(graph_.best, best.data(), 0, ggml_nbytes(graph_.best));
    if (logits) {
        logits->resize(size_t(p.vocab_size) * size_t(B));
        ggml_backend_tensor_get(graph_.logits, logits->data(), 0, ggml_nbytes(graph_.logits));
    }
    return best;
}

} // namespace vwedjat::cohere_transcribe_2
