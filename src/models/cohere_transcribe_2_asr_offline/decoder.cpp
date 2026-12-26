// SPDX-License-Identifier: Apache-2.0
//
// The decoder: token embedding -> dec_layer blocks (causal self-attention with rotary
// positions and grouped key/value heads, cross-attention over the encoder frames, gated
// feed-forward, each after an RMSNorm) -> RMSNorm -> the embedding again as the output
// projection. A request joins with its encoder frames and the prompt, in one pass, and then
// takes a step with every other request that is being transcribed, a token each, until its
// transcript ends. The keys and values of a request's earlier tokens, and those of its
// encoder frames, stay on the device in its slot.

#include "models/cohere_transcribe_2_asr_offline/cohere_transcribe_2_asr_offline.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace vwedjat::cohere_transcribe_2_asr_offline {

DecoderWeights DecoderWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t D = p.dec_embd, dk = p.dec_head_dim, H = p.dec_head, Hkv = p.dec_kv_head, ff = p.dec_ff;
    const std::string root = "transf_decoder._decoder.";
    DecoderWeights w;
    w.embed     = ml.require(root + "embedding.token_embedding.weight", {D, p.vocab_size});
    for (uint32_t i = 0; i < p.dec_layer; ++i) {
        const std::string pre = root + "layers." + std::to_string(i) + ".";
        auto req = [&](const char * name, std::vector<int64_t> shape) { return ml.require_f32(pre + name, shape); };
        DecoderLayer L{};
        L.self_norm  = req("self_norm.weight", {D});
        // the query, key and value projections read the same input: one product
        L.qkv        = ml.require_stacked(pre + "self_attention.qkv_proj.weight", {{pre + "self_attention.q_proj.weight", {D, H * dk}},
                                                                                    {pre + "self_attention.k_proj.weight", {D, Hkv * dk}},
                                                                                    {pre + "self_attention.v_proj.weight", {D, Hkv * dk}}});
        L.out        = ml.require(pre + "self_attention.o_proj.weight", {H * dk, D});
        {
            const std::vector<float> q = ml.read_host(pre + "self_attention.q_norm.weight", {dk});
            const std::vector<float> k = ml.read_host(pre + "self_attention.k_norm.weight", {dk});
            std::vector<float> both;
            for (int64_t h = 0; h < H + Hkv; ++h) both.insert(both.end(), (h < H ? q : k).begin(), (h < H ? q : k).end());
            L.qk_norm = ml.computed(pre + "self_attention.qk_norm.weight", {dk, H + Hkv}, std::move(both));
        }
        L.cross_norm = req("cross_norm.weight", {D});
        L.cq         = ml.require(pre + "cross_attention.q_proj.weight", {D, H * dk});
        L.ck         = ml.require(pre + "cross_attention.k_proj.weight", {D, H * dk});
        L.cv         = ml.require(pre + "cross_attention.v_proj.weight", {D, H * dk});
        L.cout       = ml.require(pre + "cross_attention.o_proj.weight", {H * dk, D});
        L.cq_norm    = req("cross_attention.q_norm.weight", {dk});
        L.ck_norm    = req("cross_attention.k_norm.weight", {dk});
        L.ff_norm    = req("ffn_norm.weight", {D});
        L.ff.gate_w  = ml.require(pre + "ffn.gate_proj.weight", {D, ff});
        L.ff.up_w    = ml.require(pre + "ffn.up_proj.weight", {D, ff});
        L.ff.down_w  = ml.require(pre + "ffn.down_proj.weight", {ff, D});
        w.layers.push_back(L);
    }
    w.final_norm = ml.require_f32(root + "final_norm.weight", {D});
    return w;
}

namespace {

// GraphRunner key of the graph a request joins with; the step graphs take the keys after it
constexpr uint64_t kJoinKey = 1;

// Memory the kept step graphs may hold together; the one in use is kept whatever its size.
constexpr size_t kGraphBytes = size_t(512) << 20;

// A step's attention reads the first tokens and frames of the slots in use, up to a round
// number, so that few shapes come up and their graphs are kept: tokens to a power of two
// from kTokenBucket, frames to a multiple of kFrameBucket. With many slots the attention
// costs what it reads, and the buckets are small. With kFewSlots or fewer it costs its
// kernel's launch, and CUDA's kernel for one query, the faster one, takes keys in multiples
// of kWideBucket: 2.4% faster for one request on an RTX 3060, 1% slower with 11 slots.
constexpr int64_t kTokenBucket = 32, kFrameBucket = 64, kWideBucket = 256, kFewSlots = 4;

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

// down(silu(gate x) * (up x)), no biases
ggml_tensor * feed_forward(ggml_context * ctx, const FeedForward & f, ggml_tensor * x) {
    return ggml_mul_mat(ctx, f.down_w, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, f.gate_w, x), ggml_mul_mat(ctx, f.up_w, x)));
}

// The queries and keys of a layer's self-attention, normalized per head and turned by their
// token's angles: [dk, H + Hkv, tokens], a token's H query heads then its Hkv key heads, from
// the stacked projection `qkv` [(H + 2 Hkv) dk, tokens]. `pos` holds the tokens' positions.
ggml_tensor * queries_keys(ggml_context * ctx, const Params & p, const DecoderLayer & Lw, ggml_tensor * qkv, ggml_tensor * pos) {
    const int64_t dk = p.dec_head_dim, heads = p.dec_head + p.dec_kv_head;
    ggml_tensor * qk = ggml_view_3d(ctx, qkv, dk, heads, pos->ne[0], size_t(dk) * sizeof(float), qkv->nb[1], 0);
    qk = ggml_mul(ctx, ggml_rms_norm(ctx, qk, p.dec_rms_eps), Lw.qk_norm);
    return ggml_rope_ext(ctx, qk, pos, nullptr, int(dk), GGML_ROPE_TYPE_NEOX, 0, p.dec_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

// what the attention's mask holds, in half precision: 0 on what a query sees, -infinity on the rest
ggml_fp16_t seen_value() { return ggml_fp32_to_fp16(0.0f); }
ggml_fp16_t unseen_value() { return ggml_fp32_to_fp16(-INFINITY); }

} // namespace

Decoder::Decoder(const Shared & s, GraphRunner & gr, int max_slots)
    : s_(s), gr_(gr), n_slots_(max_slots), items_(size_t(max_slots)) {
    if (max_slots < 1) throw std::logic_error("cohere-transcribe-2-asr-offline: a decoder of " + std::to_string(max_slots) + " slots");
}

Decoder::~Decoder() {
    if (st_.buf) ggml_backend_buffer_free(st_.buf);
    if (st_.ctx) ggml_free(st_.ctx);
}

// The keys and values of every slot, allocated at the first request: of a transcript's
// tokens per self-attention, and of the encoder frames per cross-attention. A token or a
// frame is a column ([dk, tokens]), which is what the attention reads and what an indexed
// write takes, and the slot is outermost, so that a step reads the slots in use as they lie.
void Decoder::allocate() {
    const Params & p = s_.p;
    const int64_t dk = p.dec_head_dim, H = p.dec_head, Hkv = p.dec_kv_head, L = p.dec_layer, R = p.max_length;
    // room for the longest utterance, up to the round number of frames a step reads
    const int64_t S = (p.enc_frames(p.max_mel_frames) + kWideBucket - 1) / kWideBucket * kWideBucket;
    const ggml_init_params params = {ggml_tensor_overhead() * size_t(4 * L), nullptr, /*no_alloc =*/ true};
    st_.ctx = ggml_init(params);
    for (int64_t l = 0; l < L; ++l) {
        // In half precision, as the attention reads them: a step reads the keys and values of
        // every slot in use, which is as much memory as the decoder's weights once a dozen
        // requests are being transcribed.
        st_.self_k.push_back(ggml_new_tensor_4d(st_.ctx, GGML_TYPE_F16, dk, R, Hkv, n_slots_));
        st_.self_v.push_back(ggml_new_tensor_4d(st_.ctx, GGML_TYPE_F16, dk, R, Hkv, n_slots_));
        st_.cross_k.push_back(ggml_new_tensor_4d(st_.ctx, GGML_TYPE_F16, dk, S, H, n_slots_));
        st_.cross_v.push_back(ggml_new_tensor_4d(st_.ctx, GGML_TYPE_F16, dk, S, H, n_slots_));
    }
    st_.buf = ggml_backend_alloc_ctx_tensors_from_buft(st_.ctx, ggml_backend_dev_buffer_type(gr_.device()));
    if (!st_.buf) {
        throw std::runtime_error("cohere-transcribe-2-asr-offline: cannot allocate the decoder's keys and values for " +
                                 std::to_string(n_slots_) + " requests");
    }
    // A step reads keys and values past what a request wrote and masks them: they must be
    // numbers, not whatever the memory held.
    for (int64_t l = 0; l < L; ++l) {
        for (ggml_tensor * t : {st_.self_k[size_t(l)], st_.self_v[size_t(l)], st_.cross_k[size_t(l)], st_.cross_v[size_t(l)]}) {
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
    }
    st_.frames = S;
}

// A request's first pass: the keys and values of its encoder frames, which every later
// step's cross-attention reads, and the start token and the prompt in one go, which gives
// the transcript's first token. Its graph is built for the request: it comes once.
bool Decoder::join(int slot, const float * enc, int n_frames) {
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    if (slot < 0 || slot >= n_slots_) {
        throw std::logic_error("cohere-transcribe-2-asr-offline: slot " + std::to_string(slot) + " of " + std::to_string(n_slots_));
    }
    if (!st_.ctx) allocate();
    const int64_t D = p.dec_embd, dk = p.dec_head_dim, H = p.dec_head, Hkv = p.dec_kv_head, n = n_frames;
    const int64_t P = 1 + int64_t(s_.prompt.size()); // the start token and the prompt
    const float  scale = 1.0f / std::sqrt(float(dk));
    const size_t head  = size_t(dk) * sizeof(float);
    if (n < 1 || n > p.enc_frames(p.max_mel_frames)) {
        throw std::runtime_error("cohere-transcribe-2-asr-offline: an utterance of " + std::to_string(n) +
                                 " encoder frames, the decoder takes 1 to " + std::to_string(p.enc_frames(p.max_mel_frames)));
    }

    ggml_context * ctx = gr_.begin(kJoinKey, 256 + 128 * size_t(p.dec_layer));
    ggml_tensor * frames = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n);
    ggml_tensor * tok    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P);
    ggml_tensor * pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P); // 0 .. P - 1
    ggml_tensor * causal = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, P, P); // [keys, queries]: a token sees itself and the ones before it
    for (ggml_tensor * t : {frames, tok, pos, causal}) ggml_set_input(t);
    // [dk, heads, columns] as the attention reads it: a head's columns side by side
    auto by_head = [&](ggml_tensor * t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
    // into the slot's first columns of a cache; the result is that part of the cache, written
    auto store = [&](ggml_tensor * from, ggml_tensor * cache) {
        return ggml_cpy(ctx, from, ggml_view_3d(ctx, cache, dk, from->ne[1], from->ne[2], cache->nb[1], cache->nb[2], size_t(slot) * cache->nb[3]));
    };

    ggml_tensor * x = ggml_get_rows(ctx, w.embed, tok); // [D, P]
    for (uint32_t l = 0; l < p.dec_layer; ++l) {
        const DecoderLayer & Lw = w.layers[l];

        // causal self-attention among the P tokens; their keys and values are the slot's first P
        {
            ggml_tensor * xn = rms_norm(ctx, x, Lw.self_norm, p.dec_rms_eps);
            ggml_tensor * qkv = ggml_mul_mat(ctx, Lw.qkv, xn);
            ggml_tensor * qk  = queries_keys(ctx, p, Lw, qkv, pos);
            ggml_tensor * q   = by_head(ggml_view_3d(ctx, qk, dk, H, P, head, qk->nb[2], 0));                                  // [dk, P, H]
            ggml_tensor * k   = store(by_head(ggml_view_3d(ctx, qk, dk, Hkv, P, head, qk->nb[2], size_t(H) * head)), st_.self_k[l]); // [dk, P, Hkv]
            ggml_tensor * v   = store(by_head(ggml_view_3d(ctx, qkv, dk, Hkv, P, head, qkv->nb[1], size_t(H + Hkv) * head)), st_.self_v[l]);
            ggml_tensor * heads = ggml_flash_attn_ext(ctx, q, k, v, causal, scale, 0.0f, 0.0f);                              // [dk, H, P]
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.out, ggml_reshape_2d(ctx, heads, H * dk, P)));
        }

        // cross-attention over the encoder frames, whose keys and values are the slot's
        {
            ggml_tensor * ck = rms_norm(ctx, ggml_reshape_2d(ctx, ggml_mul_mat(ctx, Lw.ck, frames), dk, H * n), Lw.ck_norm, p.dec_rms_eps);
            ggml_tensor * k  = store(by_head(ggml_reshape_3d(ctx, ck, dk, H, n)), st_.cross_k[l]);                           // [dk, n, H]
            ggml_tensor * v  = store(by_head(ggml_reshape_3d(ctx, ggml_mul_mat(ctx, Lw.cv, frames), dk, H, n)), st_.cross_v[l]);

            ggml_tensor * xn = rms_norm(ctx, x, Lw.cross_norm, p.dec_rms_eps);
            ggml_tensor * q  = rms_norm(ctx, ggml_reshape_2d(ctx, ggml_mul_mat(ctx, Lw.cq, xn), dk, H * P), Lw.cq_norm, p.dec_rms_eps);
            ggml_tensor * heads = ggml_flash_attn_ext(ctx, by_head(ggml_reshape_3d(ctx, q, dk, H, P)), k, v, nullptr, scale, 0.0f, 0.0f);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.cout, ggml_reshape_2d(ctx, heads, H * dk, P)));
        }

        x = ggml_add(ctx, x, feed_forward(ctx, Lw.ff, rms_norm(ctx, x, Lw.ff_norm, p.dec_rms_eps)));
    }
    // the token after the prompt: from the last of the P columns
    ggml_tensor * last = ggml_view_2d(ctx, x, D, 1, x->nb[1], size_t(P - 1) * x->nb[1]);
    ggml_tensor * best = ggml_argmax(ctx, ggml_mul_mat(ctx, w.embed, rms_norm(ctx, last, w.final_norm, p.dec_rms_eps)));
    ggml_set_output(best);
    ggml_cgraph * gf = gr_.graph(best);
    gr_.alloc(gf);

    std::vector<int32_t> tokens = {p.start_id};
    tokens.insert(tokens.end(), s_.prompt.begin(), s_.prompt.end());
    std::vector<int32_t>     at(static_cast<size_t>(P));
    std::vector<ggml_fp16_t> m(size_t(P * P), unseen_value());
    for (int64_t t = 0; t < P; ++t) {
        at[size_t(t)] = int32_t(t);
        std::fill_n(m.begin() + t * P, t + 1, seen_value());
    }
    ggml_backend_tensor_set(frames, enc, 0, ggml_nbytes(frames));
    ggml_backend_tensor_set(tok, tokens.data(), 0, ggml_nbytes(tok));
    ggml_backend_tensor_set(pos, at.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(causal, m.data(), 0, ggml_nbytes(causal));
    gr_.compute(gf);
    int32_t first = 0;
    ggml_backend_tensor_get(best, &first, 0, sizeof(first));

    Item & item = items_[size_t(slot)];
    item = Item{};
    item.frames = n_frames;
    item.fed    = size_t(P);
    if (first == p.eos_id || item.fed >= size_t(p.max_length)) return true; // nothing was said
    item.active = true;
    item.last   = first;
    item.tokens.push_back(first);
    return false;
}

// The graph of a step for the first `B` slots, whose attention reads the first `n` tokens
// and `nc` frames of each. Nothing else of a step is in its shape: the place each slot's
// token is written to is an input, so the graph is computed again as it is.
Decoder::Step & Decoder::build(int64_t B, int64_t n, int64_t nc, uint64_t key) {
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t dk = p.dec_head_dim, H = p.dec_head, Hkv = p.dec_kv_head;
    const float  scale = 1.0f / std::sqrt(float(dk));
    const size_t head  = size_t(dk) * sizeof(float);

    ggml_context * ctx = gr_.begin(key, 128 + 96 * size_t(p.dec_layer));
    Step g;
    g.tok   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    g.at    = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, 1, 1, B);     // the place of each slot's token: its position
    g.pos   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);           // the same, for the rotary angles
    g.seen  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, 1, 1, B);  // 0 up to a slot's position, -infinity after
    g.heard = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nc, 1, 1, B); // 0 on a slot's frames, -infinity past its utterance's end
    for (ggml_tensor * t : {g.tok, g.at, g.pos, g.seen, g.heard}) ggml_set_input(t);
    // the first `count` columns of the slots in use, as they lie
    auto in_use = [&](ggml_tensor * t, int64_t count) { return ggml_view_4d(ctx, t, dk, count, t->ne[2], B, t->nb[1], t->nb[2], t->nb[3], 0); };

    ggml_tensor * x = ggml_get_rows(ctx, w.embed, g.tok); // [D, B]
    for (uint32_t l = 0; l < p.dec_layer; ++l) {
        const DecoderLayer & Lw = w.layers[l];

        // self-attention over the transcript so far, this token included
        {
            ggml_tensor * xn = rms_norm(ctx, x, Lw.self_norm, p.dec_rms_eps);
            ggml_tensor * qkv = ggml_mul_mat(ctx, Lw.qkv, xn);
            ggml_tensor * qk  = queries_keys(ctx, p, Lw, qkv, g.pos);
            // each as [dk, 1, heads, B]: a slot's heads lie side by side in its column
            ggml_tensor * q = ggml_view_4d(ctx, qk, dk, 1, H, B, head, head, qk->nb[2], 0);
            ggml_tensor * k = ggml_view_4d(ctx, qk, dk, 1, Hkv, B, head, head, qk->nb[2], size_t(H) * head);
            ggml_tensor * v = ggml_view_4d(ctx, qkv, dk, 1, Hkv, B, head, head, qkv->nb[1], size_t(H + Hkv) * head);
            // the token's keys and values into the cache, then the cache with them in it
            ggml_tensor * ks = ggml_set_rows(ctx, in_use(st_.self_k[l], st_.self_k[l]->ne[1]), k, g.at);
            ggml_tensor * vs = ggml_set_rows(ctx, in_use(st_.self_v[l], st_.self_v[l]->ne[1]), v, g.at);
            ggml_tensor * heads = ggml_flash_attn_ext(ctx, q, in_use(ks, n), in_use(vs, n), g.seen,
                                                      scale, 0.0f, 0.0f);                           // [dk, H, 1, B]
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.out, ggml_reshape_2d(ctx, heads, H * dk, B)));
        }

        // cross-attention over the slot's encoder frames
        {
            ggml_tensor * xn = rms_norm(ctx, x, Lw.cross_norm, p.dec_rms_eps);
            ggml_tensor * q  = rms_norm(ctx, ggml_reshape_2d(ctx, ggml_mul_mat(ctx, Lw.cq, xn), dk, H * B), Lw.cq_norm, p.dec_rms_eps);
            ggml_tensor * heads = ggml_flash_attn_ext(ctx, ggml_reshape_4d(ctx, q, dk, 1, H, B), in_use(st_.cross_k[l], nc),
                                                      in_use(st_.cross_v[l], nc), g.heard, scale, 0.0f, 0.0f);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, Lw.cout, ggml_reshape_2d(ctx, heads, H * dk, B)));
        }

        x = ggml_add(ctx, x, feed_forward(ctx, Lw.ff, rms_norm(ctx, x, Lw.ff_norm, p.dec_rms_eps)));
    }
    g.best = ggml_argmax(ctx, ggml_mul_mat(ctx, w.embed, rms_norm(ctx, x, w.final_norm, p.dec_rms_eps))); // of [vocab, B]
    ggml_set_output(g.best);
    g.gf = gr_.graph(g.best);
    gr_.alloc(g.gf);
    g.generation = gr_.generation(key);

    steps_[key] = g;
    // every shape keeps its memory: give back that of the shapes used longest ago
    for (;;) {
        size_t total = 0;
        auto oldest = steps_.end();
        for (auto it = steps_.begin(); it != steps_.end(); ++it) {
            total += gr_.bytes(it->first);
            if (it->first != key && (oldest == steps_.end() || it->second.used < oldest->second.used)) oldest = it;
        }
        if (total <= kGraphBytes || oldest == steps_.end()) break;
        gr_.release(oldest->first);
        steps_.erase(oldest);
    }
    return steps_[key];
}

std::vector<bool> Decoder::step(const std::vector<int> & slots) {
    const Params & p = s_.p;
    const int64_t R = p.max_length;
    if (slots.empty()) return {};
    size_t  longest = 0;
    int64_t frames = 0;
    for (const int slot : slots) {
        if (slot < 0 || slot >= n_slots_ || !items_[size_t(slot)].active) {
            throw std::logic_error("cohere-transcribe-2-asr-offline: a step of slot " + std::to_string(slot) + ", which holds no transcript");
        }
        longest = std::max(longest, items_[size_t(slot)].fed);
        frames  = std::max(frames, int64_t(items_[size_t(slot)].frames));
    }
    // the slots in use, up to the highest one of this step, and how much of them the attention reads
    const int64_t B = *std::max_element(slots.begin(), slots.end()) + 1;
    const int64_t bucket = B <= kFewSlots ? kWideBucket : kFrameBucket;
    int64_t n = B <= kFewSlots ? kWideBucket : kTokenBucket;
    while (n < int64_t(longest) + 1) n *= 2;
    n = std::min(n, R);
    const int64_t nc = std::min((frames + bucket - 1) / bucket * bucket, st_.frames);
    const uint64_t key = (kJoinKey + 1) + (uint64_t(B) << 40 | uint64_t(n) << 20 | uint64_t(nc));
    auto it = steps_.find(key);
    Step & g = it != steps_.end() && it->second.generation == gr_.generation(key) ? it->second : build(B, n, nc, key);
    g.used = ++calls_;

    // A slot of this step reads the token it gave last, at its position. The other slots up
    // to B compute along; what they write goes where their next token will, or to a free
    // slot's first place: nothing of a transcript is lost. A free slot sees and hears
    // everything, so that its numbers stay numbers.
    std::vector<int32_t>     tokens(size_t(B), p.eos_id), pos(size_t(B), 0);
    std::vector<int64_t>     at(size_t(B), 0);
    std::vector<ggml_fp16_t> seen(size_t(n * B), unseen_value()), heard(size_t(nc * B), unseen_value());
    for (int64_t b = 0; b < B; ++b) {
        const Item & item = items_[size_t(b)];
        const bool   run  = std::find(slots.begin(), slots.end(), int(b)) != slots.end();
        const int64_t place = item.active ? std::min(int64_t(item.fed), R - 1) : 0;
        if (run) tokens[size_t(b)] = item.last;
        at[size_t(b)]  = place;
        pos[size_t(b)] = int32_t(place);
        std::fill_n(seen.begin() + b * n, std::min(place + 1, n), seen_value());
        std::fill_n(heard.begin() + b * nc, item.active ? std::min(int64_t(item.frames), nc) : nc, seen_value());
    }
    ggml_backend_tensor_set(g.tok, tokens.data(), 0, ggml_nbytes(g.tok));
    ggml_backend_tensor_set(g.at, at.data(), 0, ggml_nbytes(g.at));
    ggml_backend_tensor_set(g.pos, pos.data(), 0, ggml_nbytes(g.pos));
    ggml_backend_tensor_set(g.seen, seen.data(), 0, ggml_nbytes(g.seen));
    ggml_backend_tensor_set(g.heard, heard.data(), 0, ggml_nbytes(g.heard));
    gr_.compute(g.gf);
    std::vector<int32_t> next(static_cast<size_t>(B));
    ggml_backend_tensor_get(g.best, next.data(), 0, ggml_nbytes(g.best));

    std::vector<bool> ended;
    for (const int slot : slots) {
        Item & item = items_[size_t(slot)];
        ++item.fed;
        const int32_t t   = next[size_t(slot)];
        const bool    end = t == p.eos_id || item.fed >= size_t(p.max_length);
        if (end) {
            item.active = false;
        } else {
            item.tokens.push_back(t);
            item.last = t;
        }
        ended.push_back(end);
    }
    return ended;
}

void Decoder::leave(int slot) {
    items_.at(size_t(slot)).active = false;
}

const std::vector<int32_t> & Decoder::tokens(int slot) const {
    return items_.at(size_t(slot)).tokens;
}

std::vector<std::vector<int32_t>> Decoder::greedy(const std::vector<const float *> & enc, const std::vector<int> & n_frames) {
    metrics::Span span("decoder");
    const size_t B = enc.size();
    if (B == 0 || n_frames.size() != B || B > size_t(n_slots_)) {
        throw std::logic_error("cohere-transcribe-2-asr-offline: " + std::to_string(B) + " utterances with " +
                               std::to_string(n_frames.size()) + " lengths for " + std::to_string(n_slots_) + " slots");
    }
    std::vector<int> slots;
    for (size_t b = 0; b < B; ++b) {
        if (!join(int(b), enc[b], n_frames[b])) slots.push_back(int(b));
    }
    while (!slots.empty()) {
        const std::vector<bool> ended = step(slots);
        std::vector<int> left;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!ended[i]) left.push_back(slots[i]);
        }
        slots.swap(left);
    }
    std::vector<std::vector<int32_t>> out;
    for (size_t b = 0; b < B; ++b) out.push_back(tokens(int(b)));
    return out;
}

std::string Decoder::detokenize(const std::vector<int32_t> & tokens) const {
    static const std::string kWordStart = "\xE2\x96\x81"; // "▁"
    std::string text;
    for (const int32_t t : tokens) {
        if (t < 0 || size_t(t) >= s_.vocab.size()) continue;
        const std::string & piece = s_.vocab[size_t(t)];
        // control tokens: <unk>, <pad>, <|...|>
        if (piece == "<unk>" || piece == "<pad>") continue;
        if (piece.size() >= 4 && piece.compare(0, 2, "<|") == 0 && piece.compare(piece.size() - 2, 2, "|>") == 0) continue;
        // a byte the vocabulary has no piece for: <0xHH>
        if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>') {
            text += char(std::stoi(piece.substr(3, 2), nullptr, 16));
            continue;
        }
        size_t at = 0;
        for (;;) {
            const size_t mark = piece.find(kWordStart, at);
            text.append(piece, at, mark == std::string::npos ? std::string::npos : mark - at);
            if (mark == std::string::npos) break;
            text += ' ';
            at = mark + kWordStart.size();
        }
    }
    const size_t from = text.find_first_not_of(' ');
    if (from == std::string::npos) return "";
    return text.substr(from, text.find_last_not_of(' ') - from + 1);
}

} // namespace vwedjat::cohere_transcribe_2_asr_offline
