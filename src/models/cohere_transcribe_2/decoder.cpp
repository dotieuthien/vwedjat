// SPDX-FileCopyrightText: Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat: a batch of slots, each with its own self-attention cache and
// position, and the cross-attention keys and values computed once per request.
//
// Pre-norm Transformer decoder: causal self-attention with grouped K/V heads and rotary
// positions, cross-attention to the encoder's frames, SwiGLU; queries and keys are normalized.
//
// A step reads the caches up to the longest request of its batch. Its graph depends on that
// length and on the number of requests, both rounded up to a few values, so that a graph is
// run again (and CUDA replays it) instead of being built for every step.
//
// Where the slots of the batch are near each other, it is the first slots of the pool, those
// without a token to read included, and attention reads the caches where they lie. Copying them
// out, as a batch of scattered slots does, takes as long as the attention itself.

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vwedjat::cohere_transcribe_2 {

namespace {

// lengths of the text and of the audio that a graph reads are multiples of these
constexpr int64_t kTextStep = 64, kAudioStep = 64;
constexpr int64_t kAudioBlock = 32; // frames that a write of the cross-attention cache stores side by side

// graphs of the runner: the cross-attention's, then those of the steps. The steps' stay
// allocated, up to so many and so much memory; past it the one not used for longest goes.
constexpr uint64_t kCrossKey = 0, kStepKey = 1;
constexpr size_t   kMaxGraphs = 64, kGraphBytes = size_t(2) << 30;

int64_t round_up(int64_t n, int64_t step) { return (n + step - 1) / step * step; }

// 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, ..: at most a third of a batch is there to fill it up
int64_t batch_shape(int64_t n) {
    int64_t b = 1;
    while (b < n) b *= 2;
    return b >= 4 && b / 4 * 3 >= n ? b / 4 * 3 : b;
}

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
    self.v_layout = KVLayout::PositionFirst;
    cross          = self;
    cross.name     = "cross-attention";
    cross.history  = KVHistory::Static;
    cross.n_heads  = p.dec_heads;
    cross.block    = kAudioBlock;
    cross.capacity = round_up(p.max_encoder_frames(), kAudioBlock);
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
    : KVCachePool("cohere-transcribe-2 decoder", device, max_slots, /*padding_slots =*/ 1, histories(p)) {}

Decoder::Decoder(const Shared & s, GraphRunner & gr, int max_slots) : s_(s), gr_(gr), kv_(s.p, s.device, max_slots), graphs_(kMaxGraphs) {}

void Decoder::begin(const std::vector<Source> & sources) {
    metrics::Span span("cross_kv");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t N = int64_t(sources.size()), d = p.dec_embd, hd = p.dec_head_dim, H = p.dec_heads;
    int longest = 0;
    for (const Source & src : sources) {
        if (src.n_frames < 1 || src.n_frames > p.max_encoder_frames()) {
            throw std::logic_error("cohere-transcribe-2: " + std::to_string(src.n_frames) + " encoder frames, a slot holds 1 to " +
                                   std::to_string(p.max_encoder_frames()));
        }
        longest = std::max(longest, src.n_frames);
    }
    const int64_t Te = round_up(longest, kAudioBlock);

    // room for every tensor of the graph: ggml aborts past the limit
    ggml_context * ctx = gr_.begin(kCrossKey, 64 + 32 * size_t(p.dec_layers));
    ggml_tensor * enc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, Te * N); // zeros past the end of each
    const KVWriteRows rows = kv_.write_rows(ctx, kv_.kCross, N, Te);
    ggml_set_input(enc);
    std::vector<ggml_tensor *> stores;
    std::vector<std::pair<std::string, ggml_tensor *>> traced;
    for (uint32_t l = 0; l < p.dec_layers; ++l) {
        const DecoderLayerWeights & Lw = w.layers[l];
        // blocks of frames, one after the other
        const auto heads = [&](ggml_tensor * weight) {
            return ggml_reshape_4d(ctx, ggml_mul_mat(ctx, weight, enc), hd, H, kAudioBlock, Te / kAudioBlock * N);
        };
        ggml_tensor * k = rms_norm(ctx, heads(Lw.xk), of_layer(ctx, w.xk_norm, l), p.dec_eps), * v = heads(Lw.xv);
        if (trace) {
            for (ggml_tensor * t : {k, v}) ggml_set_output(t);
            traced.emplace_back("cross_k." + std::to_string(l), k);
            traced.emplace_back("cross_v." + std::to_string(l), v);
        }
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)); // [hd, block, H, ..]
        v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [block, hd, H, ..]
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

// n tokens of each of B slots, which read text and audio positions of the caches
Decoder::Graph & Decoder::graph(int64_t n, int64_t B, int64_t text, int64_t audio, bool in_place) {
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t d = p.dec_embd, hd = p.dec_head_dim, H = p.dec_heads, KV = p.dec_kv_heads, rep = H / KV;
    const int64_t nB = n * B;
    const float scale = 1.0f / std::sqrt(float(hd));

    size_t at = 0; // the graph of this shape, else the place of the one not used for longest
    for (size_t i = 0; i < graphs_.size(); ++i) {
        Graph & g = graphs_[i];
        if (g.gf && g.n == n && g.B == B && g.text == text && g.audio == audio && g.in_place == in_place) {
            g.used = ++calls_;
            return g;
        }
        if (g.used < graphs_[at].used) at = i;
    }

    graphs_[at] = Graph{}; // none, should the new one fail
    Graph g;
    ggml_context * ctx = gr_.begin(kStepKey + at, 64 + 128 * size_t(p.dec_layers));
    g.n          = n;
    g.B          = B;
    g.text       = text;
    g.audio      = audio;
    g.in_place   = in_place;
    g.tokens     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nB);
    g.pos        = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nB);
    if (!in_place) {
        g.self  = kv_.read_rows(ctx, kv_.kSelf, B, text);
        g.cross = kv_.read_rows(ctx, kv_.kCross, B, audio);
    }
    g.next       = kv_.write_rows(ctx, kv_.kSelf, B, n);
    g.self_mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, text, n * rep, 1, B);
    g.cross_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, audio, n, 1, B);
    for (ggml_tensor * t : {g.tokens, g.pos, g.self_mask, g.cross_mask}) ggml_set_input(t);

    // the first positions of the first B slots: k [hd, n_positions, heads, B], v [n_positions, hd, heads, B]
    const auto first_slots = [&](KVPair pool, KVPair state, int64_t n_positions) {
        const auto view = [&](ggml_tensor * shape, ggml_tensor * t, int64_t ne0, int64_t ne1) {
            t = ggml_reshape_4d(ctx, t, shape->ne[0], shape->ne[1], shape->ne[2], shape->ne[3]);
            return ggml_view_4d(ctx, t, ne0, ne1, t->ne[2], B, t->nb[1], t->nb[2], t->nb[3], 0);
        };
        return KVPair{view(pool.k, state.k, hd, n_positions), view(pool.v, state.v, n_positions, hd)};
    };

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
            const KVPair pool = kv_.state(kv_.kSelf, int(l)), now = kv_.write(ctx, g.next, int(l), {k, v});
            const KVPair all  = in_place ? first_slots(pool, now, text) : kv_.read(ctx, g.self, now);
            k = all.k; // [hd, text, KV, B]
            v = all.v; // [text, hd, KV, B]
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
            const KVPair pool = kv_.state(kv_.kCross, int(l));
            const KVPair src  = in_place ? first_slots(pool, pool, audio) : kv_.read(ctx, g.cross, pool);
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
    g.used      = ++calls_;
    graphs_[at] = g;
    for (;;) {
        size_t total = 0, oldest = at;
        for (size_t i = 0; i < graphs_.size(); ++i) {
            if (!graphs_[i].gf) continue;
            total += gr_.bytes(kStepKey + i);
            if (i != at && (oldest == at || graphs_[i].used < graphs_[oldest].used)) oldest = i;
        }
        if (total <= kGraphBytes || oldest == at) return graphs_[at];
        gr_.release(kStepKey + oldest);
        graphs_[oldest] = Graph{};
    }
}

std::vector<int32_t> Decoder::forward(const std::vector<int> & slots, const std::vector<std::vector<int32_t>> & tokens,
                                      std::vector<float> * logits) {
    metrics::Span span("decoder");
    const Params & p = s_.p;
    const int64_t n_slots = int64_t(slots.size()), rep = p.dec_heads / p.dec_kv_heads;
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
    int64_t text = 0, audio = 0; // the longest of the batch
    for (const int slot : slots) {
        text  = std::max(text, kv_.length(kv_.kSelf, slot) + n);
        audio = std::max(audio, kv_.length(kv_.kCross, slot));
    }
    text  = std::min(round_up(text, kTextStep), kv_.capacity(kv_.kSelf));
    audio = std::min(round_up(audio, kAudioStep), kv_.capacity(kv_.kCross));
    int64_t B = batch_shape(n_slots); // the items past the slots fill the batch up
    std::vector<int> items = slots;   // the slot of each item

    // In place, the slots up to the last of the batch are items, whether they have a token or
    // not. One that has none writes its next position, which nothing reads before it is
    // written again: not possible for one that is full.
    const int64_t first_B = std::min(batch_shape(*std::max_element(slots.begin(), slots.end()) + 1), int64_t(kv_.max_slots()));
    bool in_place = first_B <= 2 * B;
    for (int slot = 0; slot < first_B && in_place; ++slot) in_place = kv_.length(kv_.kSelf, slot) + n <= kv_.capacity(kv_.kSelf);
    if (in_place) {
        B = first_B;
        items.resize(size_t(B));
        std::iota(items.begin(), items.end(), 0);
    }
    std::vector<int> source(size_t(B), -1); // the entry of `slots` and `tokens` that each item is
    for (size_t i = 0; i < slots.size(); ++i) {
        int & from = source[in_place ? size_t(slots[i]) : i];
        if (from >= 0) throw std::logic_error("cohere-transcribe-2: slot " + std::to_string(slots[i]) + " is in the batch twice");
        from = int(i);
    }

    const Graph & g = graph(n, B, text, audio, in_place);
    // Validate the append before using the new token positions as mask bounds.
    kv_.set_rows(g.next, items);

    std::vector<int32_t> ids(size_t(n * B), 0), pos(size_t(n * B), 0);
    std::vector<float> self(size_t(text * n * rep * B), -INFINITY), cross(size_t(audio * n * B), -INFINITY);
    for (int64_t b = 0; b < B; ++b) {
        // what fills the batch up sees a position, so that its scores are numbers
        const int     from   = source[size_t(b)];
        const bool    real   = from >= 0;
        const int64_t n_past = real ? kv_.length(kv_.kSelf, slots[size_t(from)]) : 0, n_enc = real ? kv_.length(kv_.kCross, slots[size_t(from)]) : 1;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t at = n_past + i;
            if (real) ids[size_t(b * n + i)] = tokens[size_t(from)][size_t(i)];
            pos[size_t(b * n + i)] = int32_t(at);
            // each token sees itself and those before it
            for (int64_t r = 0; r < rep; ++r) std::fill_n(self.begin() + ((b * rep + r) * n + i) * text, at + 1, 0.0f);
            std::fill_n(cross.begin() + (b * n + i) * audio, n_enc, 0.0f);
        }
    }
    const auto set = [](ggml_tensor * t, const auto & data) { ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t)); };
    set(g.tokens, ids);
    set(g.pos, pos);
    if (!in_place) {
        kv_.set_rows(g.self, slots);
        kv_.set_rows(g.cross, slots);
    }
    set(g.self_mask, self);
    set(g.cross_mask, cross);
    gr_.compute(g.gf);
    for (const int slot : slots) kv_.commit(kv_.kSelf, slot, n);
    std::vector<int32_t> of_item(static_cast<size_t>(B)), best;
    ggml_backend_tensor_get(g.best, of_item.data(), 0, of_item.size() * sizeof(int32_t));
    if (logits) logits->resize(size_t(p.vocab_size) * slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        const size_t b = in_place ? size_t(slots[i]) : i;
        best.push_back(of_item[b]);
        if (logits) ggml_backend_tensor_get(g.logits, logits->data() + i * p.vocab_size, b * g.logits->nb[1], g.logits->nb[1]);
    }
    return best;
}

} // namespace vwedjat::cohere_transcribe_2
