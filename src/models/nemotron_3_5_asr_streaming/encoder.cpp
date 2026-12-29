// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from parakeet.cpp:
// Copyright (c) 2025 Jason Ni
// Licensed under the MIT License.
//
// Modified for vwedjat.
//
// Cache-aware FastConformer encoder. Per chunk: causal conv subsampling (x subsampling)
// -> drop the overlap frames -> n_layer conformer blocks (FF/2, rel-pos MHSA over
// the K/V cache with the chunk in it, causal conv over [conv cache | chunk], FF/2, LN) -> language
// prompt fusion -> joint.enc.
// The caches of every slot live on the device; each graph reads and writes the rows of its
// slots.

#include "models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat::nemotron_3_5_asr_streaming {

int64_t batch_shape(int64_t n, int64_t max) {
    int64_t b = 1;
    while (b < n) b *= 2;
    if (b >= 4 && b / 4 * 3 >= n) b = b / 4 * 3;
    return std::min(b, max);
}

int64_t max_padding(int64_t max) {
    int64_t most = 0;
    for (int64_t n = 1; n <= max; ++n) most = std::max(most, batch_shape(n, max) - n);
    return most;
}

std::vector<int32_t> state_rows(const std::vector<int> & slots, int64_t B, int max_slots) {
    std::vector<int32_t> rows(slots.begin(), slots.end());
    for (int64_t b = int64_t(slots.size()); b < B; ++b) rows.push_back(int32_t(max_slots + b - int64_t(slots.size())));
    return rows;
}

int64_t Params::sub_bins() const {
    // each stride-2 conv with causal padding (2 left, 1 right) maps f bins to f / 2 + 1:
    // 128 -> 65 -> 33 -> 17 for Nemotron
    int64_t f = n_mels;
    for (uint32_t s = subsampling; s > 1; s /= 2) f = f / 2 + 1;
    return f;
}

std::vector<float> rel_pos_encoding(int64_t d, int64_t max_len) {
    // float32 throughout, as transformers' NemotronAsrStreamingEncoderRelPositionalEncoding
    std::vector<float> inv_freq(size_t(d / 2));
    for (int64_t i = 0; i < d / 2; ++i) inv_freq[size_t(i)] = 1.0f / std::pow(10000.0f, float(2 * i) / float(d));
    std::vector<float> pe(size_t(d * (2 * max_len - 1)));
    for (int64_t r = 0; r < 2 * max_len - 1; ++r) {
        const float pos = float(max_len - 1 - r);
        for (int64_t i = 0; i < d / 2; ++i) {
            const float x = pos * inv_freq[size_t(i)];
            pe[size_t(r * d + 2 * i)]     = std::sin(x);
            pe[size_t(r * d + 2 * i + 1)] = std::cos(x);
        }
    }
    return pe;
}

// Tensor names are the NeMo module paths, as the GGUF converter writes them; other
// checkpoints are renamed to them (kHfNames).
EncoderWeights EncoderWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t d = p.n_embd, ff = p.n_ff, c = p.sub_channels;
    EncoderWeights w;

    // subsampling: conv 3x3 -> [dw 3x3, pw 1x1] x 2, each 3x3 with stride 2, then a linear
    const char *  ids[5]    = {"0", "2", "3", "5", "6"};
    const int64_t shape[5][4] = {{3, 3, 1, c}, {3, 3, 1, c}, {1, 1, c, c}, {3, 3, 1, c}, {1, 1, c, c}};
    for (int i = 0; i < 5; ++i) {
        const std::string pre = std::string("encoder.pre_encode.conv.") + ids[i];
        w.sub_conv_w[i] = ml.require(pre + ".weight", {shape[i][0], shape[i][1], shape[i][2], shape[i][3]});
        w.sub_conv_b[i] = ml.require(pre + ".bias", {c});
    }
    w.sub_out_w = ml.require("encoder.pre_encode.out.weight", {c * p.sub_bins(), d});
    w.sub_out_b = ml.require("encoder.pre_encode.out.bias", {d});
    // computed; NVIDIA's GGUF also stores it
    w.pos_emb   = ml.computed("encoder.pos_enc.pe", {d, 2 * int64_t(p.pos_emb_max) - 1}, rel_pos_encoding(d, p.pos_emb_max));
    ml.ignore_prefix("encoder.pos_enc.pe");

    const int64_t head_dim = d / p.n_head;
    for (uint32_t i = 0; i < p.n_layer; ++i) {
        const std::string pre = "encoder.layers." + std::to_string(i) + ".";
        auto req = [&](const char * name, std::vector<int64_t> shape) { return ml.require(pre + name, shape); };
        ConformerLayer L;
        L.ff1_norm_w  = req("norm_feed_forward1.weight", {d});
        L.ff1_norm_b  = req("norm_feed_forward1.bias", {d});
        L.ff1_up      = req("feed_forward1.linear1.weight", {d, ff});
        L.ff1_down    = req("feed_forward1.linear2.weight", {ff, d});
        L.att_norm_w  = req("norm_self_att.weight", {d});
        L.att_norm_b  = req("norm_self_att.bias", {d});
        L.q           = req("self_attn.linear_q.weight", {d, d});
        L.k           = req("self_attn.linear_k.weight", {d, d});
        L.v           = req("self_attn.linear_v.weight", {d, d});
        L.out         = req("self_attn.linear_out.weight", {d, d});
        L.pos         = req("self_attn.linear_pos.weight", {d, d});
        L.pos_bias_u  = req("self_attn.pos_bias_u", {head_dim, p.n_head});
        L.pos_bias_v  = req("self_attn.pos_bias_v", {head_dim, p.n_head});
        L.conv_norm_w = req("norm_conv.weight", {d});
        L.conv_norm_b = req("norm_conv.bias", {d});
        L.pw1         = req("conv.pointwise_conv1.weight", {d, 2 * d});
        L.dw          = req("conv.depthwise_conv.weight", {p.conv_kernel, 1, d});
        L.dw_norm_w   = req("conv.batch_norm.weight", {d});
        L.dw_norm_b   = req("conv.batch_norm.bias", {d});
        L.pw2         = req("conv.pointwise_conv2.weight", {d, d});
        L.ff2_norm_w  = req("norm_feed_forward2.weight", {d});
        L.ff2_norm_b  = req("norm_feed_forward2.bias", {d});
        L.ff2_up      = req("feed_forward2.linear1.weight", {d, ff});
        L.ff2_down    = req("feed_forward2.linear2.weight", {ff, d});
        L.out_norm_w  = req("norm_out.weight", {d});
        L.out_norm_b  = req("norm_out.bias", {d});
        w.layers.push_back(L);
    }
    return w;
}

namespace {

// Zero padding before (lp) and after (rp) along each dim. Right-pads, then rolls the
// zeros to the front: Metal's PAD kernel rejects left padding.
ggml_tensor * pad(ggml_context * ctx, ggml_tensor * t, int lp0, int rp0, int lp1, int rp1) {
    ggml_tensor * r = ggml_pad_ext(ctx, t, 0, lp0 + rp0, 0, lp1 + rp1, 0, 0, 0, 0);
    if (lp0 == 0 && lp1 == 0) return r;
    return ggml_roll(ctx, r, lp0, lp1, 0, 0);
}

ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), w), b);
}

ggml_tensor * feed_forward(ggml_context * ctx, ggml_tensor * x, ggml_tensor * up, ggml_tensor * down) {
    return ggml_mul_mat(ctx, down, ggml_silu(ctx, ggml_mul_mat(ctx, up, x)));
}

// conv 2D + bias; a stride-2 conv pads causally, (2, 1) on both axes
ggml_tensor * conv2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, bool depthwise,
                     int stride) {
    if (stride == 2) x = pad(ctx, x, 2, 1, 2, 1);
    // The one-node depthwise conv: ggml_conv_2d_dw() multiplies the kernel with F16 columns,
    // which CUDA only does for an F16 kernel; an F32 kernel would send that product to the CPU.
    ggml_tensor * y = depthwise ? ggml_conv_2d_dw_direct(ctx, w, x, stride, stride, 0, 0, 1, 1)
                                : ggml_conv_2d(ctx, w, x, stride, stride, 0, 0, 1, 1);
    return ggml_add(ctx, ggml_cont(ctx, y), ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
}

} // namespace

ggml_tensor * rel_scores(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys) {
    const int64_t P = scores->ne[0], n = scores->ne[1];
    if (P != n_keys + n - 1) {
        throw std::logic_error("nemotron-3.5-asr-streaming: scores of " + std::to_string(P) + " positions for " + std::to_string(n) +
                                 " frames and " + std::to_string(n_keys) + " keys");
    }
    // a column of the view starts a row before the next one of `scores`
    return ggml_view_4d(ctx, scores, n_keys, n, scores->ne[2], scores->ne[3], size_t(P - 1) * scores->nb[0], scores->nb[2],
                        scores->nb[3], size_t(n - 1) * scores->nb[0]);
}

// GraphRunner key of the one-time graph; the chunk graphs take the keys after it
constexpr uint64_t kPrecomputeKey = 0;

// Memory the chunk graphs may hold together. A graph grows with the chunks of its call;
// the one in use is kept whatever its size.
constexpr size_t kGraphBytes = size_t(2) << 30;

namespace {

KVGroupConfig encoder_history(const Params & p) {
    KVGroupConfig c;
    c.name     = "self-attention";
    c.history  = KVHistory::SlidingWindow;
    c.n_layers = p.n_layer;
    c.n_heads  = p.n_head;
    c.head_dim = p.n_embd / p.n_head;
    c.capacity = p.left_context + p.chunk_enc();
    c.block    = p.chunk_enc();
    c.k_layout = KVLayout::DimFirst;
    c.v_layout = KVLayout::PositionFirst;
    return c;
}

// The items that fill a batch up write a chunk each, and a slot has room for a ring of them.
int padding_slots(const Params & p, int max_batch) {
    const int64_t blocks = p.left_context / p.chunk_enc() + 1;
    return int((max_padding(max_batch) + blocks - 1) / blocks);
}

} // namespace

NemotronEncoderKVCachePool::NemotronEncoderKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots, int max_batch)
    : KVCachePool("nemotron-3.5-asr-streaming encoder", device, max_slots, padding_slots(p, max_batch), {encoder_history(p)}),
      chunk_(p.chunk_enc()) {}

void NemotronEncoderKVCachePool::start(int slot, int ring_block) { reset_at(kSelf, slot, ring_block * chunk_); }

Encoder::Encoder(const Shared & s, GraphRunner & gr, int max_slots, int max_batch)
    : s_(s), gr_(gr), max_slots_(max_slots), max_batch_(std::min(max_batch, max_slots)), kv_(s.p, gr.device(), max_slots, max_batch_) {
    const Params & p = s.p;
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, L = p.left_context, T = p.chunk_enc();
    const int64_t kv = L + T, rows = kv + T - 1;
    ggml_init_params params = {ggml_tensor_overhead() * (2 * p.n_layer + 1), nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        LayerState st;
        // the last rows are those of the items that fill a batch up (state_rows)
        st.conv = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, d, p.conv_kernel - 1, max_slots + max_padding(max_batch_));
        st.pos  = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, dk, rows, H);
        state_.push_back(st);
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(gr.device()));
    if (!buf_) {
        ggml_free(ctx_);
        throw std::runtime_error(std::string("nemotron-3.5-asr-streaming: cannot allocate the encoder's conv caches on ") +
                                 ggml_backend_dev_name(gr.device()));
    }
    ggml_backend_buffer_clear(buf_, 0);
    precompute();
}

Encoder::~Encoder() {
    ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

// linear_pos over the fixed window of relative positions the cached attention
// addresses: chunk-invariant, so once per layer instead of once per chunk.
void Encoder::precompute() {
    const Params & p = s_.p;
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, T = p.chunk_enc();
    const int64_t kv = p.left_context + T, len = 2 * kv - 1, rows = kv + T - 1;

    ggml_context * ctx = gr_.begin(kPrecomputeKey, 64 + 16 * size_t(p.n_layer));
    ggml_tensor * pe   = s_.enc.pos_emb; // row r: relative position pos_emb_max - 1 - r
    ggml_tensor * win  = ggml_view_2d(ctx, pe, d, len, pe->nb[1], size_t(p.pos_emb_max - kv) * pe->nb[1]);
    ggml_cgraph * gf   = nullptr;
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        ggml_tensor * pos = ggml_mul_mat(ctx, s_.enc.layers[l].pos, win);                       // [d, len]
        pos = ggml_permute(ctx, ggml_reshape_3d(ctx, pos, dk, H, len), 0, 2, 1, 3);             // [dk, len, H]
        pos = ggml_view_3d(ctx, pos, dk, rows, H, pos->nb[1], pos->nb[2], 0);
        ggml_tensor * store = ggml_cpy(ctx, pos, state_[l].pos);
        if (!gf) gf = gr_.graph(store);
        else     ggml_build_forward_expand(gf, store);
    }
    gr_.alloc(gf);
    gr_.compute(gf);
    gr_.release(kPrecomputeKey); // run once
}

void Encoder::reset_slot(int slot, int ring_block) {
    kv_.start(slot, ring_block);
    for (const LayerState & st : state_) {
        ggml_backend_tensor_memset(st.conv, 0, size_t(slot) * st.conv->nb[2], st.conv->nb[2]);
    }
}

// The graph of a batch of B streams, a chunk each: built once per shape and kept while the
// runner still holds it.
void Encoder::build(int64_t B, bool fuse, uint64_t key) {
    const Params & p = s_.p;
    const EncoderWeights & w = s_.enc;
    const DecoderWeights & dec = s_.dec;
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, L = p.left_context, T = p.chunk_enc();
    const int64_t kv = L + T, K = p.conv_kernel, n_frames = p.chunk_mel();

    // room for every tensor of the graph: ggml aborts past the limit
    ggml_context * ctx = gr_.begin(key, 512 + 224 * size_t(p.n_layer));
    std::vector<ggml_tensor *> stores; // conv cache write-backs, after every read of that cache

    ggml_tensor * mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, p.n_mels, n_frames, 1, B);
    // The chunk goes over its item's oldest block, which its frames no longer see, before they
    // read the ring: the kv keys are the left_context frames before the chunk and the chunk.
    ggml_tensor * mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kv, T, 1, B);
    const KVReadRows  past = kv_.read_rows(ctx, kv_.kSelf, B, kv);
    const KVWriteRows next = kv_.write_rows(ctx, kv_.kSelf, B, T);
    ggml_tensor * conv_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    // which position scores, computed oldest key first, belong to the keys as they lie in the
    // ring: the same for all layers
    ggml_tensor * pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kv * B);
    for (ggml_tensor * t : {mel_in, mask, pos_ids, conv_rows}) ggml_set_input(t);
    // Before a stream's first chunk there is nothing: its mel frames start with zeros, and
    // what the first two stride-2 stages make of those zeros (their biases) is zeroed too,
    // so that every stage pads the chunk with zeros as when it had fewer frames. 1 elsewhere.
    ggml_tensor * sub_mask[2] = {nullptr, nullptr};
    auto silence = [&](ggml_tensor * t, int stage) {
        sub_mask[stage] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, t->ne[1], 1, B);
        ggml_set_input(sub_mask[stage]);
        return ggml_mul(ctx, t, sub_mask[stage]);
    };

    // B is the batch. Activations are [d, T * B]: the frames of item b are columns b * T .. b * T + T - 1.

    // subsampling; conv input is (W = mel bin, H = frame, C, N = batch)
    ggml_tensor * x = mel_in;
    x = silence(ggml_relu(ctx, conv2d(ctx, x, w.sub_conv_w[0], w.sub_conv_b[0], false, 2)), 0);
    x = conv2d(ctx, x, w.sub_conv_w[1], w.sub_conv_b[1], true, 2);
    x = silence(ggml_relu(ctx, conv2d(ctx, x, w.sub_conv_w[2], w.sub_conv_b[2], false, 1)), 1);
    x = conv2d(ctx, x, w.sub_conv_w[3], w.sub_conv_b[3], true, 2);
    x = ggml_relu(ctx, conv2d(ctx, x, w.sub_conv_w[4], w.sub_conv_b[4], false, 1));
    // (bins, frames, channels, batch) -> (bins * channels, frames * batch): bins innermost, as NeMo's view(b, t, c * f)
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    const int64_t frames = x->ne[2];
    x = ggml_reshape_2d(ctx, x, x->ne[0] * x->ne[1], frames * B);
    x = ggml_add(ctx, ggml_mul_mat(ctx, w.sub_out_w, x), w.sub_out_b);
    if (p.xscaling) x = ggml_scale(ctx, x, std::sqrt(float(d)));

    // a chunk re-reads pre_encode_cache mel frames of the one before: drop what they produced
    const int64_t drop = p.drop_extra;
    if (frames - drop != T) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: subsampling gave " + std::to_string(frames) +
                                 " frames, expected " + std::to_string(T + drop));
    }
    if (drop > 0) {
        x = ggml_reshape_3d(ctx, x, d, frames, B);
        x = ggml_cont(ctx, ggml_view_3d(ctx, x, d, T, B, x->nb[1], x->nb[2], size_t(drop) * x->nb[1]));
        x = ggml_reshape_2d(ctx, x, d, T * B);
    }

    const float scale = 1.0f / std::sqrt(float(dk));
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        const ConformerLayer & Lw = w.layers[l];
        const LayerState &     st = state_[l];

        // FF1 (half step)
        ggml_tensor * res = x;
        ggml_tensor * h   = feed_forward(ctx, layer_norm(ctx, res, Lw.ff1_norm_w, Lw.ff1_norm_b), Lw.ff1_up, Lw.ff1_down);
        res = ggml_add(ctx, res, ggml_scale(ctx, h, 0.5f));

        // MHSA with relative positions over [cache | the call's frames]. K / V are cached
        // after projection, which per frame equals NeMo's cache of the layer input.
        {
            ggml_tensor * xn = layer_norm(ctx, res, Lw.att_norm_w, Lw.att_norm_b);
            ggml_tensor * q  = ggml_mul_mat(ctx, Lw.q, xn);
            // per head, the way the products below read them: K as [dk, frames], V as [frames, dk]
            ggml_tensor * k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, Lw.k, xn), dk, H, T, B);
            ggml_tensor * v = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, Lw.v, xn), dk, H, T, B);
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)); // [dk, T, H, B]
            v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [T, dk, H, B]

            // written first, then read with the rest: the frames stay in ring order, and the
            // mask and the positions follow them
            const KVPair ring = kv_.read(ctx, past, kv_.write(ctx, next, int(l), {k, v})); // [dk, kv, H, B] and [kv, dk, H, B]

            ggml_tensor * q_p = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q, dk, H, T, B), 0, 2, 1, 3)); // [dk, T, H, B]
            ggml_tensor * qu  = ggml_add(ctx, q_p, ggml_reshape_3d(ctx, Lw.pos_bias_u, dk, 1, H));
            ggml_tensor * qv  = ggml_add(ctx, q_p, ggml_reshape_3d(ctx, Lw.pos_bias_v, dk, 1, H));

            ggml_tensor * ac = ggml_mul_mat(ctx, ring.k, qu);        // [kv, T, H, B] content
            ggml_tensor * bd = ggml_mul_mat(ctx, st.pos, qv);        // [P, T, H, B] position: row r is kv - 1 - r frames back

            // from oldest first to the order of the keys: the keys become rows to pick
            bd = ggml_cont(ctx, ggml_permute(ctx, rel_scores(ctx, bd, kv), 2, 0, 1, 3)); // [T, H, kv, B]
            bd = ggml_get_rows(ctx, ggml_reshape_2d(ctx, bd, T * H, kv * B), pos_ids);
            bd = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, bd, T * H, kv, B), 1, 0, 2, 3)); // [kv, T * H, B]
            bd = ggml_reshape_4d(ctx, bd, kv, T, H, B);

            ggml_tensor * scores = ggml_scale(ctx, ggml_add(ctx, ac, bd), scale);
            scores = ggml_add(ctx, scores, mask);
            ggml_tensor * attn = ggml_soft_max(ctx, scores);

            ggml_tensor * heads = ggml_mul_mat(ctx, ring.v, attn);                  // [dk, T, H, B]
            heads = ggml_cont(ctx, ggml_permute(ctx, heads, 0, 2, 1, 3));            // [dk, H, T, B]
            res = ggml_add(ctx, res, ggml_mul_mat(ctx, Lw.out, ggml_reshape_2d(ctx, heads, d, T * B)));
        }

        // conv module: pointwise + GLU, causal depthwise over [conv cache | chunk], LN, SiLU, pointwise
        {
            ggml_tensor * xn = layer_norm(ctx, res, Lw.conv_norm_w, Lw.conv_norm_b);
            ggml_tensor * y  = ggml_mul_mat(ctx, Lw.pw1, xn);                                        // [2d, T * B]
            ggml_tensor * a  = ggml_cont(ctx, ggml_view_2d(ctx, y, d, T * B, y->nb[1], 0));
            ggml_tensor * g  = ggml_cont(ctx, ggml_view_2d(ctx, y, d, T * B, y->nb[1], size_t(d) * ggml_element_size(y)));
            ggml_tensor * glu = ggml_mul(ctx, a, ggml_sigmoid(ctx, g));                              // [d, T * B]
            glu = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, glu, d, T, B), 1, 0, 2, 3)); // [T, d, B]

            ggml_tensor * table = ggml_reshape_2d(ctx, st.conv, d * (K - 1), st.conv->ne[2]); // a row per slot
            ggml_tensor * cc = ggml_reshape_3d(ctx, ggml_get_rows(ctx, table, conv_rows), d, K - 1, B);
            ggml_tensor * u  = ggml_concat(ctx, ggml_cont(ctx, ggml_permute(ctx, cc, 1, 0, 2, 3)), glu, 0); // [K - 1 + T, d, B]
            ggml_tensor * last = ggml_cont(ctx, ggml_view_3d(ctx, u, K - 1, d, B, u->nb[1], u->nb[2], size_t(T) * ggml_element_size(u)));
            last = ggml_cont(ctx, ggml_permute(ctx, last, 1, 0, 2, 3));                              // [d, K - 1, B]
            stores.push_back(ggml_set_rows(ctx, table, ggml_reshape_2d(ctx, last, d * (K - 1), B), conv_rows));

            // As a 2-D depthwise conv of height 1: that op is one node with a batch axis, where
            // ggml_conv_1d_dw() expands the input into columns and multiplies them with the kernel.
            ggml_tensor * dw = ggml_conv_2d_dw_direct(ctx, ggml_reshape_4d(ctx, Lw.dw, K, 1, 1, d),
                                                      ggml_reshape_4d(ctx, u, K - 1 + T, 1, d, B), 1, 1, 0, 0, 1, 1); // [T, 1, d, B]
            dw = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, dw, T, d, B), 1, 0, 2, 3));   // [d, T, B]
            dw = ggml_silu(ctx, layer_norm(ctx, ggml_reshape_2d(ctx, dw, d, T * B), Lw.dw_norm_w, Lw.dw_norm_b));
            res = ggml_add(ctx, res, ggml_mul_mat(ctx, Lw.pw2, dw));
        }

        // FF2 (half step), output norm
        h   = feed_forward(ctx, layer_norm(ctx, res, Lw.ff2_norm_w, Lw.ff2_norm_b), Lw.ff2_up, Lw.ff2_down);
        res = ggml_add(ctx, res, ggml_scale(ctx, h, 0.5f));
        x   = layer_norm(ctx, res, Lw.out_norm_w, Lw.out_norm_b);
    }

    // language prompt fusion: [frame ; one-hot prompt] -> MLP -> frame
    ggml_tensor * onehot = nullptr;
    if (fuse) {
        onehot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.n_prompts, T * B);
        ggml_set_input(onehot);
        ggml_tensor * hdn = ggml_relu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, dec.prompt_w[0], ggml_concat(ctx, x, onehot, 0)), dec.prompt_b[0]));
        x = ggml_add(ctx, ggml_mul_mat(ctx, dec.prompt_w[1], hdn), dec.prompt_b[1]);
    }
    ggml_tensor * proj = ggml_add(ctx, ggml_mul_mat(ctx, dec.joint_enc_w, x), dec.joint_enc_b); // [joint_dim, T * B]
    ggml_set_output(proj);

    ggml_cgraph * gf = gr_.graph(proj);
    for (ggml_tensor * t : stores) ggml_build_forward_expand(gf, t);
    gr_.alloc(gf);
    graphs_[key] = {key, gr_.generation(key), ++calls_, gf, mel_in, mask, pos_ids, conv_rows, past, next,
                    {sub_mask[0], sub_mask[1]}, onehot, proj};

    // every shape keeps its memory: give back that of the shapes used longest ago
    for (;;) {
        size_t total = 0;
        auto oldest = graphs_.end();
        for (auto it = graphs_.begin(); it != graphs_.end(); ++it) {
            total += gr_.bytes(it->first);
            if (it->first != key && (oldest == graphs_.end() || it->second.used < oldest->second.used)) oldest = it;
        }
        if (total <= kGraphBytes || oldest == graphs_.end()) break;
        gr_.release(oldest->first);
        graphs_.erase(oldest);
    }
}

void Encoder::forward(const std::vector<EncoderInput> & items, std::vector<float> & out) {
    metrics::Span span("encoder");
    const Params & p = s_.p;
    const int64_t L = p.left_context, T = p.chunk_enc(), kv = L + T, n = int64_t(items.size());
    const int64_t B = batch_shape(n, max_batch_); // the items past n are silence

    if (n < 1 || n > max_batch_) {
        throw std::logic_error("nemotron-3.5-asr-streaming: encoder batch of " + std::to_string(n) + " items, the encoder takes " +
                                 std::to_string(max_batch_));
    }
    const DecoderWeights & dec = s_.dec;
    const bool fuse = items[0].prompt >= 0 && dec.prompt_w[0];
    for (const EncoderInput & item : items) {
        if ((item.prompt >= 0) != (items[0].prompt >= 0)) {
            throw std::logic_error("nemotron-3.5-asr-streaming: items with and without a language prompt in one encoder batch");
        }
        if (item.prompt >= int64_t(p.n_prompts)) {
            throw std::logic_error("nemotron-3.5-asr-streaming: language prompt " + std::to_string(item.prompt) + ", the model has " +
                                     std::to_string(p.n_prompts));
        }
    }

    // one graph per shape, built and allocated once
    const uint64_t key = kPrecomputeKey + 1 + (uint64_t(B) * 2 + (fuse ? 1 : 0));
    {
        const auto it = graphs_.find(key);
        if (it == graphs_.end() || it->second.generation != gr_.generation(key)) build(B, fuse, key);
    }
    Graph & graph = graphs_.at(key);
    graph.used    = ++calls_;
    ggml_cgraph * gf     = graph.gf;
    ggml_tensor * mel_in = graph.mel_in, * mask = graph.mask;
    ggml_tensor * onehot = graph.onehot, * proj = graph.proj;

    const size_t mel_bytes = size_t(p.n_mels) * size_t(p.chunk_mel()) * sizeof(float);
    silence_.resize(mel_bytes / sizeof(float), 0.0f);
    const EncoderInput silence{-1, silence_.data(), 0, items[0].prompt, false};
    std::vector<float>   m(size_t(kv * T * B), 0.0f);
    std::vector<int>     slots; // the items past n take padding slots
    std::vector<int32_t> pos(size_t(kv * B));
    std::vector<float>   oh(onehot ? size_t(p.n_prompts) * size_t(T * B) : 0, 0.0f);
    std::vector<float>   sub[2];
    for (int stage = 0; stage < 2; ++stage) sub[stage].assign(size_t(ggml_nelements(graph.sub_mask[stage])), 1.0f);
    for (int64_t b = 0; b < B; ++b) {
        const EncoderInput & item = b < n ? items[size_t(b)] : silence;
        if (item.first) {
            // the first_pad() zero frames are half as many after each stage
            for (int stage = 0; stage < 2; ++stage) {
                const int64_t frames = graph.sub_mask[stage]->ne[1], zeros = p.first_pad() >> (stage + 1);
                std::fill_n(sub[stage].begin() + std::ptrdiff_t(b * frames), zeros, 0.0f);
            }
        }
        ggml_backend_tensor_set(mel_in, item.mel, size_t(b) * mel_bytes, mel_bytes);
        // the chunk goes over the ring's oldest block, from frame `at`
        const int64_t at = b < n ? kv_.next(kv_.kSelf, item.slot) : 0;
        if (b < n) slots.push_back(item.slot);
        // NeMo's warm-up rule: the first left_context - cache_filled cache rows are not real frames yet
        const int64_t empty = std::max<int64_t>(0, L - item.cache_filled);
        // Key j is the `age`th frame of the ring, oldest first, once the chunk is in it: its last T.
        for (int64_t j = 0; j < kv; ++j) {
            const int64_t age = (j - at - T + 2 * kv) % kv;
            pos[size_t(b * kv + j)] = int32_t(b * kv + age);
            if (age >= empty) continue;
            for (int64_t i = 0; i < T; ++i) m[size_t((b * T + i) * kv + j)] = -1e9f;
        }
        if (onehot) {
            for (int64_t t = 0; t < T; ++t) oh[size_t(b * T + t) * p.n_prompts + size_t(item.prompt)] = 1.0f;
        }
    }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    kv_.set_rows(graph.past, slots);
    kv_.set_rows(graph.next, slots);
    ggml_backend_tensor_set(graph.conv_rows, state_rows(slots, B, max_slots_).data(), 0, ggml_nbytes(graph.conv_rows));
    ggml_backend_tensor_set(graph.pos_ids, pos.data(), 0, ggml_nbytes(graph.pos_ids));
    for (int stage = 0; stage < 2; ++stage) {
        ggml_backend_tensor_set(graph.sub_mask[stage], sub[stage].data(), 0, ggml_nbytes(graph.sub_mask[stage]));
    }
    if (onehot) ggml_backend_tensor_set(onehot, oh.data(), 0, ggml_nbytes(onehot));
    gr_.compute(gf);
    for (const int slot : slots) kv_.commit(kv_.kSelf, slot, T);

    out.resize(size_t(p.joint_dim) * size_t(T * n));
    ggml_backend_tensor_get(proj, out.data(), 0, out.size() * sizeof(float));
}

} // namespace vwedjat::nemotron_3_5_asr_streaming
