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
// The batch is the first slots of the pool, those without a token to read included, and
// attention reads the caches where they lie: copying them out takes as long as the attention
// itself. Only next to a slot too full for that are the caches copied.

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
// (of what a flash attention kernel of the CUDA patch takes at a time)
constexpr int64_t kTextStep = 128, kAudioStep = 128;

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
    self.capacity = round_up(p.max_length, kTextStep);
    self.type     = GGML_TYPE_F16; // what flash attention reads as it is
    cross          = self;
    cross.name     = "cross-attention";
    cross.history  = KVHistory::Static;
    cross.n_heads  = p.dec_heads;
    cross.block    = CohereDecoderKVCachePool::kCrossBlock;
    cross.capacity = round_up(p.max_encoder_frames(), kAudioStep);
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

Decoder::Decoder(const Shared & s, GraphRunner & gr, CohereDecoderKVCachePool & kv) : s_(s), gr_(gr), kv_(kv), lengths_(size_t(kv.max_slots())), graphs_(kMaxGraphs) {}

void Decoder::end(int slot) { lengths_.at(size_t(slot)) = Length{}; }

void Decoder::set_rows(const KVWriteRows & rows, const std::vector<int> & slots, const std::vector<int64_t> & first) const {
    const bool    self   = rows.group == kv_.kSelf;
    const int64_t H      = self ? s_.p.dec_kv_heads : s_.p.dec_heads, block = self ? 1 : CohereDecoderKVCachePool::kCrossBlock;
    const int64_t blocks = kv_.capacity(rows.group) / block; // of a head
    std::vector<int32_t> ids;
    for (size_t b = 0; b < slots.size(); ++b) {
        for (int64_t i = 0; i < rows.n_positions / block; ++i) {
            for (int64_t h = 0; h < H; ++h) ids.push_back(int32_t((slots[b] * H + h) * blocks + first[b] / block + i));
        }
    }
    ggml_backend_tensor_set(rows.k, ids.data(), 0, ggml_nbytes(rows.k)); // rows.v is the same: both are [head_dim, capacity, heads]
}

void Decoder::begin(const std::vector<Source> & sources, const EncodedFrames & frames) {
    metrics::Span span("cross_kv");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t block = CohereDecoderKVCachePool::kCrossBlock, N = int64_t(sources.size()), hd = p.dec_head_dim, H = p.dec_heads;
    int64_t longest = 0;
    for (const Source & src : sources) {
        if (src.n_frames < 1 || src.n_frames > frames.capacity()) {
            throw std::logic_error("cohere-transcribe-2: " + std::to_string(src.n_frames) + " encoder frames, a slot holds 1 to " +
                                   std::to_string(frames.capacity()));
        }
        longest = std::max(longest, src.n_frames);
    }
    const int64_t Te = round_up(longest, block);

    // room for every tensor of the graph: ggml aborts past the limit
    ggml_context * ctx = gr_.begin(kCrossKey, 64 + 48 * size_t(p.dec_layers));
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Te * N);
    ggml_tensor * to  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N); // the slots
    for (ggml_tensor * t : {ids, to}) ggml_set_input(t);
    // zeros for one tensor of each slot: every tensor of the caches takes them, the smaller ones a part
    const int64_t self_size = p.dec_head_dim * p.dec_kv_heads * kv_.capacity(kv_.kSelf), cross_size = hd * H * kv_.capacity(kv_.kCross);
    ggml_tensor * zeros = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, std::max(self_size, cross_size) * N), 0.0f);
    const auto emptied = [&](ggml_tensor * t) {
        const int64_t size = t->ne[0] * t->ne[1] * t->ne[2];
        return ggml_set_rows(ctx, ggml_reshape_2d(ctx, t, size, t->ne[3]), ggml_view_2d(ctx, zeros, size, N, size * zeros->nb[0], 0), to);
    };
    const KVWriteRows rows = kv_.write_rows(ctx, kv_.kCross, N, Te);
    ggml_tensor * enc = ggml_get_rows(ctx, frames.table(), ids); // [dec_embd, Te * N]
    LayerRows layer_rows(ctx);
    std::vector<ggml_tensor *> stores;
    for (uint32_t l = 0; l < p.dec_layers; ++l) {
        const DecoderLayerWeights & Lw = w.layers[l];
        // blocks of frames, one after the other
        const auto heads = [&](ggml_tensor * weight) { return ggml_reshape_4d(ctx, ggml_mul_mat(ctx, weight, enc), hd, H, block, Te / block * N); };
        const auto by_head = [&](ggml_tensor * t) { return ggml_cont(ctx, ggml_permute(ctx, t, 0, 2, 1, 3)); }; // [hd, block, H, ..]
        ggml_tensor * k = by_head(rms_norm(ctx, heads(Lw.xk), layer_rows.get(w.xk_norm, l), p.dec_eps)), * v = by_head(heads(Lw.xv));
        // KVCachePool::write() after the zeros
        const auto store = [&](ggml_tensor * t, ggml_tensor * from) {
            const int64_t row = hd * block;
            t = emptied(t);
            stores.push_back(ggml_set_rows(ctx, ggml_reshape_2d(ctx, t, row, ggml_nelements(t) / row), ggml_reshape_2d(ctx, from, row, rows.k->ne[0]), rows.k));
        };
        const KVPair cross = kv_.state(kv_.kCross, int(l)), self = kv_.state(kv_.kSelf, int(l));
        store(cross.k, k);
        store(cross.v, v);
        for (ggml_tensor * t : {self.k, self.v}) stores.push_back(emptied(t));
    }
    ggml_cgraph * gf = gr_.graph(ids);
    layer_rows.expand(gf, stores);
    gr_.alloc(gf);
    // past the end of each its first frame again, which the masks hide
    std::vector<int32_t> from;
    std::vector<int>     slots;
    for (const Source & src : sources) {
        for (int64_t t = 0; t < Te; ++t) from.push_back(int32_t(src.slot * frames.capacity() + (t < src.n_frames ? t : 0)));
        slots.push_back(src.slot);
    }
    ggml_backend_tensor_set(ids, from.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(to, slots.data(), 0, ggml_nbytes(to));
    set_rows(rows, slots, std::vector<int64_t>(slots.size(), 0));
    gr_.compute(gf);
    for (const Source & src : sources) lengths_.at(size_t(src.slot)) = {0, src.n_frames};
}

// n tokens of each of B slots, which read text and audio positions of the caches
Decoder::Graph & Decoder::graph(int64_t n, int64_t B, int64_t text, int64_t audio, bool in_place) {
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t d = p.dec_embd, hd = p.dec_head_dim, H = p.dec_heads, KV = p.dec_kv_heads;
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
    g.self_mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, text, n, 1, B);
    g.cross_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, audio, n, 1, B);
    for (ggml_tensor * t : {g.tokens, g.pos, g.self_mask, g.cross_mask}) ggml_set_input(t);

    // the first positions of the first B slots: [hd, n_positions, heads, B]
    const auto first_slots = [&](KVPair pool, KVPair state, int64_t n_positions) {
        const auto view = [&](ggml_tensor * shape, ggml_tensor * t) {
            t = ggml_reshape_4d(ctx, t, shape->ne[0], shape->ne[1], shape->ne[2], shape->ne[3]);
            return ggml_view_4d(ctx, t, hd, n_positions, t->ne[2], B, t->nb[1], t->nb[2], t->nb[3], 0);
        };
        return KVPair{view(pool.k, state.k), view(pool.v, state.v)};
    };
    // q [hd, H, n, B] on the caches -> [H * hd, nB]; heads of q share those of the caches evenly
    const auto attention = [&](ggml_tensor * q, const KVPair & kv, ggml_tensor * mask) {
        ggml_tensor * out = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), kv.k, kv.v, mask, scale, 0.0f, 0.0f);
        return ggml_reshape_2d(ctx, out, H * hd, nB);
    };

    LayerRows rows(ctx);
    ggml_tensor * x = ggml_get_rows(ctx, w.embed, g.tokens); // [d, nB]
    for (uint32_t l = 0; l < p.dec_layers; ++l) {
        const DecoderLayerWeights & Lw = w.layers[l];
        const auto row = [&](ggml_tensor * t) { return rows.get(t, l); };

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
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.o, attention(ggml_reshape_4d(ctx, q, hd, H, n, B), all, g.self_mask)));
        }
        { // cross-attention
            ggml_tensor * h = rms_norm(ctx, x, row(w.cross_norm), p.dec_eps);
            ggml_tensor * q = rms_norm(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, Lw.xq, h), hd, H, n, B), row(w.xq_norm), p.dec_eps);
            const KVPair pool = kv_.state(kv_.kCross, int(l));
            const KVPair src  = in_place ? first_slots(pool, pool, audio) : kv_.read(ctx, g.cross, pool);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.xo, attention(q, src, g.cross_mask)));
        }
        ggml_tensor * h = rms_norm(ctx, x, row(w.ff_norm), p.dec_eps);
        h = ggml_mul(ctx, ggml_mul_mat(ctx, Lw.ff.up, h), ggml_silu(ctx, ggml_mul_mat(ctx, Lw.ff.gate, h)));
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.ff.down, h));
    }
    if (n > 1) x = ggml_cont(ctx, ggml_view_2d(ctx, x, d, B, size_t(n) * x->nb[1], size_t(n - 1) * x->nb[1])); // the last tokens
    g.logits = ggml_mul_mat(ctx, w.embed, rms_norm(ctx, x, w.out_norm, p.dec_eps));
    g.best   = ggml_argmax(ctx, g.logits); // on the device: the logits are 64 KiB a slot, a token 4 bytes
    for (ggml_tensor * t : {g.logits, g.best}) ggml_set_output(t);
    g.gf = gr_.graph(g.tokens);
    rows.expand(g.gf, {g.best});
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
    const int64_t n_slots = int64_t(slots.size());
    if (slots.empty() || tokens.size() != slots.size() || tokens.front().empty()) {
        throw std::logic_error("cohere-transcribe-2: decoder step of " + std::to_string(slots.size()) + " slots and tokens for " +
                               std::to_string(tokens.size()));
    }
    const int64_t n = int64_t(tokens.front().size());
    for (size_t b = 0; b < slots.size(); ++b) {
        if (int64_t(tokens[b].size()) != n || lengths_.at(size_t(slots[b])).audio == 0) {
            throw std::logic_error("cohere-transcribe-2: slot " + std::to_string(slots[b]) + " has no source, or another number of tokens");
        }
    }
    int64_t text = 0, audio = 0; // the longest of the batch
    for (const int slot : slots) {
        text  = std::max(text, lengths_[size_t(slot)].text + n);
        audio = std::max(audio, lengths_[size_t(slot)].audio);
    }
    if (text > kv_.capacity(kv_.kSelf)) {
        throw std::logic_error("cohere-transcribe-2: a slot cannot take " + std::to_string(n) + " more tokens, it holds " + std::to_string(kv_.capacity(kv_.kSelf)));
    }
    text  = std::min(round_up(text, kTextStep), kv_.capacity(kv_.kSelf));
    audio = std::min(round_up(audio, kAudioStep), kv_.capacity(kv_.kCross));
    int64_t B = batch_shape(n_slots); // the items past the slots fill the batch up
    std::vector<int> items = slots;   // the slot of each item

    // In place, the slots up to the last of the batch are items, whether they have a token or
    // not. One that has none writes its next position, which nothing reads before it is
    // written again: not possible for one that is full. A few slots far apart cost more this
    // way, but copying the caches of a full batch costs far more, and slots are given lowest first.
    const int64_t first_B = std::min(batch_shape(*std::max_element(slots.begin(), slots.end()) + 1), int64_t(kv_.max_slots()));
    bool in_place = true;
    for (int slot = 0; slot < first_B && in_place; ++slot) in_place = lengths_[size_t(slot)].text + n <= kv_.capacity(kv_.kSelf);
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
    std::vector<int64_t> first;
    for (const int slot : items) first.push_back(lengths_[size_t(slot)].text);
    for (int64_t b = int64_t(items.size()); b < B; ++b) { // what fills a copied batch up writes to the padding slot
        if ((b - n_slots + 1) * n > kv_.capacity(kv_.kSelf)) throw std::logic_error("cohere-transcribe-2: the padding slot is too small");
        items.push_back(kv_.max_slots());
        first.push_back((b - n_slots) * n);
    }
    set_rows(g.next, items, first);

    std::vector<int32_t> ids(size_t(n * B), 0), pos(size_t(n * B), 0);
    const ggml_fp16_t unseen = ggml_fp32_to_fp16(-INFINITY), seen = ggml_fp32_to_fp16(0.0f);
    std::vector<ggml_fp16_t> self(size_t(text * n * B), unseen), cross(size_t(audio * n * B), unseen);
    for (int64_t b = 0; b < B; ++b) {
        // what fills the batch up sees a position, so that its scores are numbers
        const int     from   = source[size_t(b)];
        const bool    real   = from >= 0;
        const int64_t n_past = real ? lengths_[size_t(slots[size_t(from)])].text : 0, n_enc = real ? lengths_[size_t(slots[size_t(from)])].audio : 1;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t at = n_past + i;
            if (real) ids[size_t(b * n + i)] = tokens[size_t(from)][size_t(i)];
            pos[size_t(b * n + i)] = int32_t(at);
            // each token sees itself and those before it
            std::fill_n(self.begin() + (b * n + i) * text, at + 1, seen);
            std::fill_n(cross.begin() + (b * n + i) * audio, n_enc, seen);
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
    for (const int slot : slots) lengths_[size_t(slot)].text += n;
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
