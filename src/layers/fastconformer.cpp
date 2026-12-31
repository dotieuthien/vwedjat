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
// [K/V cache | chunk], causal conv over [conv cache | chunk], FF/2, LN) -> the model's
// head (a prompt MLP, a projection), if it has one.
// The caches of every slot live on the device; each graph reads the slot's rows
// and writes them back.

#include "layers/fastconformer.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat::layers {

int64_t FastConformerParams::sub_bins() const {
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

// Tensor names are the NeMo module paths; checkpoints that spell them differently are
// renamed to them by their model.
FastConformerWeights FastConformerWeights::declare(ModelLoader & ml, const FastConformerParams & p) {
    const int64_t d = p.n_embd, ff = p.n_ff, c = p.sub_channels;
    FastConformerWeights w;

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

// ggml_conv_2d() with the columns in the kernel's precision. ggml_conv_2d() makes them halves
// whatever the kernel: right for a kernel a converter stored as halves, but a float32
// checkpoint's subsampling would lose the bits its reference computes with (1e-2 of the
// frames it gives the layers).
ggml_tensor * conv2d_full(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int stride) {
    if (w->type != GGML_TYPE_F32) return ggml_conv_2d(ctx, w, x, stride, stride, 0, 0, 1, 1);
    ggml_tensor * cols = ggml_im2col(ctx, w, x, stride, stride, 0, 0, 1, 1, true, GGML_TYPE_F32); // [in * kh * kw, out_w, out_h, batch]
    ggml_tensor * y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[1] * cols->ne[2] * cols->ne[3]),
                                   ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1] * w->ne[2], w->ne[3]));
    y = ggml_reshape_4d(ctx, y, cols->ne[1], cols->ne[2], cols->ne[3], w->ne[3]); // [out_w, out_h, batch, out]
    return ggml_cont(ctx, ggml_permute(ctx, y, 0, 1, 3, 2));
}

// conv 2D + bias; a stride-2 conv pads causally, (2, 1) on both axes
ggml_tensor * conv2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, bool depthwise,
                     int stride) {
    if (stride == 2) x = pad(ctx, x, 2, 1, 2, 1);
    // The one-node depthwise conv: ggml_conv_2d_dw() multiplies the kernel with F16 columns,
    // which CUDA only does for an F16 kernel; an F32 kernel would send that product to the CPU.
    ggml_tensor * y = depthwise ? ggml_conv_2d_dw_direct(ctx, w, x, stride, stride, 0, 0, 1, 1)
                                : conv2d_full(ctx, w, x, stride);
    return ggml_add(ctx, ggml_cont(ctx, y), ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
}

} // namespace

// Columns one row longer than the result, read as columns of the result's length, move
// column i down by i + 1.
ggml_tensor * rel_shift(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys) {
    const int64_t P = scores->ne[0], n = scores->ne[1];
    if (n_keys < P) {
        throw std::logic_error("fastconformer: rel_shift of " + std::to_string(P) + " positions to " +
                                 std::to_string(n_keys) + " keys");
    }
    ggml_tensor * t = pad(ctx, scores, 1, int(n_keys - P), 0, 0); // [n_keys + 1, n, r]
    return ggml_cont(ctx, ggml_view_3d(ctx, t, n_keys, n, t->ne[2], size_t(n_keys) * ggml_element_size(t), t->nb[2], 0));
}

// GraphRunner key of the one-time graph; the chunk graphs take the keys after it
constexpr uint64_t kPrecomputeKey = 0;

// Memory the chunk graphs may hold together. A graph grows with the chunks of its call;
// the one in use is kept whatever its size.
constexpr size_t kGraphBytes = size_t(2) << 30;

FastConformer::FastConformer(std::string model, const FastConformerParams & p, const FastConformerWeights & w,
                             const FastConformerHead & head, GraphRunner & gr, int max_slots, int max_batch)
    : model_(std::move(model)), p_(p), w_(w), head_(head), out_dim_(head.proj_w ? int64_t(head.out_dim) : int64_t(p.n_embd)),
      gr_(gr), max_slots_(max_slots), max_batch_(std::min(max_batch, max_slots)) {
    if (head.proj_w && out_dim_ != head.proj_w->ne[1]) {
        throw std::logic_error(model_ + ": the encoder's head says " + std::to_string(out_dim_) + " floats a frame, its projection gives " +
                               std::to_string(head.proj_w->ne[1]));
    }
    if (head.prompt_w[0] && head.n_prompts == 0) {
        throw std::logic_error(model_ + ": the encoder's head has a prompt MLP and no prompts");
    }
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, L = p.left_context, T = p.chunk_enc();
    const int64_t kv = L + T, rows = kv + T - 1;
    block_.assign(size_t(max_slots), 0);
    ggml_init_params params = {ggml_tensor_overhead() * (4 * p.n_layer + 1), nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        LayerState st;
        st.k    = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, d, L + T, max_slots);
        st.v    = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, d, L + T, max_slots);
        st.conv = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, d, p.conv_kernel - 1, max_slots);
        st.pos  = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, dk, rows, H);
        state_.push_back(st);
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(gr.device()));
    if (!buf_) {
        ggml_free(ctx_);
        throw std::runtime_error(model_ + ": cannot allocate the encoder caches on " +
                                 ggml_backend_dev_name(gr.device()));
    }
    ggml_backend_buffer_clear(buf_, 0);
    precompute();
}

FastConformer::~FastConformer() {
    ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

// linear_pos over the fixed window of relative positions the cached attention
// addresses: chunk-invariant, so once per layer instead of once per chunk.
void FastConformer::precompute() {
    const FastConformerParams & p = p_;
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, T = p.chunk_enc();
    const int64_t kv = p.left_context + T, len = 2 * kv - 1, rows = kv + T - 1;

    ggml_context * ctx = gr_.begin(kPrecomputeKey, 64 + 16 * size_t(p.n_layer));
    ggml_tensor * pe   = w_.pos_emb; // row r: relative position pos_emb_max - 1 - r
    ggml_tensor * win  = ggml_view_2d(ctx, pe, d, len, pe->nb[1], size_t(p.pos_emb_max - kv) * pe->nb[1]);
    ggml_cgraph * gf   = nullptr;
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        ggml_tensor * pos = ggml_mul_mat(ctx, w_.layers[l].pos, win);                       // [d, len]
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

void FastConformer::reset_slot(int slot, int ring_block) {
    for (const LayerState & st : state_) {
        for (ggml_tensor * t : {st.k, st.v, st.conv}) {
            ggml_backend_tensor_memset(t, 0, size_t(slot) * t->nb[2], t->nb[2]);
        }
    }
    const int blocks = int((p_.left_context + p_.chunk_enc()) / p_.chunk_enc());
    if (ring_block < 0 || ring_block >= blocks) {
        throw std::logic_error(model_ + ": ring block " + std::to_string(ring_block) + ", the ring has " +
                                 std::to_string(blocks));
    }
    block_[size_t(slot)] = ring_block;
}

// The graph of a batch of B streams, N chunks each: built once per shape and kept while
// the runner still holds it.
void FastConformer::build(int64_t B, int64_t N, bool fuse, uint64_t key) {
    const FastConformerParams & p = p_;
    const FastConformerWeights & w = w_;
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, L = p.left_context, T = p.chunk_enc();
    const int64_t kv = L + T, K = p.conv_kernel, S = max_slots_, n_frames = p.chunk_mel();
    // A chunk is subsampled on its own, as when it comes alone: chunk c of item b is entry
    // b * N + c of a batch of BN. The layers see an item's Tn frames in a row.
    const int64_t BN = B * N, Tn = T * N;
    const int64_t W = std::min(N, kv / T); // the chunks of a call that stay in the ring

    // room for every tensor of the graph: ggml aborts past the limit
    ggml_context * ctx = gr_.begin(key, 512 + 224 * size_t(p.n_layer));
    std::vector<ggml_tensor *> stores; // cache write-backs, after every read of the cache

    ggml_tensor * mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, p.n_mels, n_frames, 1, BN);
    // An item's frames attend to KV keys: its ring as it was before the call, then the call's
    // own frames. The mask leaves each frame the left_context frames before its chunk and the
    // chunk itself, as when the chunks come one by one.
    const int64_t KV = kv + Tn;
    ggml_tensor * mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, KV, Tn, 1, B);
    ggml_tensor * slots  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    // where the chunks' K and V go in each item's ring, and which position scores, computed
    // oldest key first, belong to the keys as they lie in the ring: the same for all layers
    ggml_tensor * k_rows  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, H * W * B);
    ggml_tensor * v_rows  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, d * W * B);
    ggml_tensor * pos_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, KV * B);
    for (ggml_tensor * t : {mel_in, mask, slots, k_rows, v_rows, pos_ids}) ggml_set_input(t);
    // Before a stream's first chunk there is nothing: its mel frames start with zeros, and
    // what the first two stride-2 stages make of those zeros (their biases) is zeroed too,
    // so that every stage pads the chunk with zeros as when it had fewer frames. 1 elsewhere.
    ggml_tensor * sub_mask[2] = {nullptr, nullptr};
    auto silence = [&](ggml_tensor * t, int stage) {
        sub_mask[stage] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, t->ne[1], 1, BN);
        ggml_set_input(sub_mask[stage]);
        return ggml_mul(ctx, t, sub_mask[stage]);
    };

    // B is the batch. Activations are [d, Tn * B]: the frames of item b are columns b * Tn .. b * Tn + Tn - 1.
    // A state tensor [.., .., max_slots] is read and written as rows of [n, max_slots].
    auto state_rows = [&](ggml_tensor * state, int64_t n) { return ggml_reshape_2d(ctx, state, n, S); };
    auto read_state = [&](ggml_tensor * state, int64_t n) { return ggml_get_rows(ctx, state_rows(state, n), slots); }; // [n, B]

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
    x = ggml_reshape_2d(ctx, x, x->ne[0] * x->ne[1], frames * BN);
    x = ggml_add(ctx, ggml_mul_mat(ctx, w.sub_out_w, x), w.sub_out_b);
    if (p.xscaling) x = ggml_scale(ctx, x, std::sqrt(float(d)));

    // a chunk re-reads pre_encode_cache mel frames of the one before: drop what they produced
    const int64_t drop = p.drop_extra;
    if (frames - drop != T) {
        throw std::runtime_error(model_ + ": subsampling gave " + std::to_string(frames) +
                                 " frames, expected " + std::to_string(T + drop));
    }
    if (drop > 0) {
        x = ggml_reshape_3d(ctx, x, d, frames, BN);
        x = ggml_cont(ctx, ggml_view_3d(ctx, x, d, T, BN, x->nb[1], x->nb[2], size_t(drop) * x->nb[1]));
        x = ggml_reshape_2d(ctx, x, d, T * BN);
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
            ggml_tensor * k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, Lw.k, xn), dk, H, Tn, B);
            ggml_tensor * v = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, Lw.v, xn), dk, H, Tn, B);
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)); // [dk, Tn, H, B]
            v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [Tn, dk, H, B]

            // The cache of an item is a ring of kv frames in that layout, read before the call
            // overwrites its oldest blocks: the frames stay in ring order, and the mask and
            // the positions follow them.
            ggml_tensor * k_all = ggml_concat(ctx, ggml_reshape_4d(ctx, read_state(st.k, d * kv), dk, kv, H, B), k, 1); // [dk, KV, H, B]
            ggml_tensor * v_all = ggml_concat(ctx, ggml_reshape_4d(ctx, read_state(st.v, d * kv), kv, dk, H, B), v, 0); // [KV, dk, H, B]

            // the chunks that stay in the ring: the last W of each item
            ggml_tensor * k_new = k, * v_new = v;
            if (W < N) {
                k_new = ggml_cont(ctx, ggml_view_4d(ctx, k, dk, T * W, H, B, k->nb[1], k->nb[2], k->nb[3], size_t((N - W) * T) * k->nb[1]));
                v_new = ggml_cont(ctx, ggml_view_4d(ctx, v, T * W, dk, H, B, v->nb[1], v->nb[2], v->nb[3], size_t((N - W) * T) * v->nb[0]));
            }
            k_new = ggml_reshape_2d(ctx, k_new, dk * T, W * H * B); // a row: a head's block
            v_new = ggml_reshape_2d(ctx, v_new, T, W * d * B);      // a row: a block of one of a head's dims
            stores.push_back(ggml_set_rows(ctx, ggml_reshape_2d(ctx, st.k, dk * T, (kv / T) * H * S), k_new, k_rows));
            stores.push_back(ggml_set_rows(ctx, ggml_reshape_2d(ctx, st.v, T, (kv / T) * d * S), v_new, v_rows));

            ggml_tensor * q_p = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q, dk, H, Tn, B), 0, 2, 1, 3)); // [dk, Tn, H, B]
            ggml_tensor * qu  = ggml_add(ctx, q_p, ggml_reshape_3d(ctx, Lw.pos_bias_u, dk, 1, H));
            ggml_tensor * qv  = ggml_add(ctx, q_p, ggml_reshape_3d(ctx, Lw.pos_bias_v, dk, 1, H));

            ggml_tensor * ac = ggml_mul_mat(ctx, k_all, qu);         // [KV, Tn, H, B] content
            ggml_tensor * bd = ggml_mul_mat(ctx, st.pos, qv);        // [P, Tn, H, B] position: row r is kv - 1 - r frames back

            bd = rel_shift(ctx, ggml_reshape_3d(ctx, bd, bd->ne[0], Tn, H * B), KV); // heads and batch items shift alike
            // from oldest first to the order of the keys: the keys become rows to pick
            bd = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, bd, KV, Tn * H, B), 1, 0, 2, 3)); // [Tn * H, KV, B]
            bd = ggml_get_rows(ctx, ggml_reshape_2d(ctx, bd, Tn * H, KV * B), pos_ids);
            bd = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, bd, Tn * H, KV, B), 1, 0, 2, 3)); // [KV, Tn * H, B]
            bd = ggml_reshape_4d(ctx, bd, KV, Tn, H, B);

            ggml_tensor * scores = ggml_scale(ctx, ggml_add(ctx, ac, bd), scale);
            scores = ggml_add(ctx, scores, mask);
            ggml_tensor * attn = ggml_soft_max(ctx, scores);

            ggml_tensor * heads = ggml_mul_mat(ctx, v_all, attn);                   // [dk, Tn, H, B]
            heads = ggml_cont(ctx, ggml_permute(ctx, heads, 0, 2, 1, 3));            // [dk, H, Tn, B]
            res = ggml_add(ctx, res, ggml_mul_mat(ctx, Lw.out, ggml_reshape_2d(ctx, heads, d, Tn * B)));
        }

        // conv module: pointwise + GLU, causal depthwise over [conv cache | chunk], LN, SiLU, pointwise
        {
            ggml_tensor * xn = layer_norm(ctx, res, Lw.conv_norm_w, Lw.conv_norm_b);
            ggml_tensor * y  = ggml_mul_mat(ctx, Lw.pw1, xn);                                        // [2d, Tn * B]
            ggml_tensor * a  = ggml_cont(ctx, ggml_view_2d(ctx, y, d, Tn * B, y->nb[1], 0));
            ggml_tensor * g  = ggml_cont(ctx, ggml_view_2d(ctx, y, d, Tn * B, y->nb[1], size_t(d) * ggml_element_size(y)));
            ggml_tensor * glu = ggml_mul(ctx, a, ggml_sigmoid(ctx, g));                              // [d, Tn * B]
            glu = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, glu, d, Tn, B), 1, 0, 2, 3)); // [Tn, d, B]

            ggml_tensor * cc = ggml_reshape_3d(ctx, read_state(st.conv, d * (K - 1)), d, K - 1, B);
            ggml_tensor * u  = ggml_concat(ctx, ggml_cont(ctx, ggml_permute(ctx, cc, 1, 0, 2, 3)), glu, 0); // [K - 1 + Tn, d, B]
            ggml_tensor * last = ggml_cont(ctx, ggml_view_3d(ctx, u, K - 1, d, B, u->nb[1], u->nb[2], size_t(Tn) * ggml_element_size(u)));
            last = ggml_cont(ctx, ggml_permute(ctx, last, 1, 0, 2, 3));                              // [d, K - 1, B]
            stores.push_back(ggml_set_rows(ctx, state_rows(st.conv, d * (K - 1)), ggml_reshape_2d(ctx, last, d * (K - 1), B), slots));

            // As a 2-D depthwise conv of height 1: that op is one node with a batch axis, where
            // ggml_conv_1d_dw() expands the input into columns and multiplies them with the kernel.
            ggml_tensor * dw = ggml_conv_2d_dw_direct(ctx, ggml_reshape_4d(ctx, Lw.dw, K, 1, 1, d),
                                                      ggml_reshape_4d(ctx, u, K - 1 + Tn, 1, d, B), 1, 1, 0, 0, 1, 1); // [Tn, 1, d, B]
            dw = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, dw, Tn, d, B), 1, 0, 2, 3));   // [d, Tn, B]
            dw = ggml_silu(ctx, layer_norm(ctx, ggml_reshape_2d(ctx, dw, d, Tn * B), Lw.dw_norm_w, Lw.dw_norm_b));
            res = ggml_add(ctx, res, ggml_mul_mat(ctx, Lw.pw2, dw));
        }

        // FF2 (half step), output norm
        h   = feed_forward(ctx, layer_norm(ctx, res, Lw.ff2_norm_w, Lw.ff2_norm_b), Lw.ff2_up, Lw.ff2_down);
        res = ggml_add(ctx, res, ggml_scale(ctx, h, 0.5f));
        x   = layer_norm(ctx, res, Lw.out_norm_w, Lw.out_norm_b);
    }

    // the head. Prompt fusion: [frame ; one-hot prompt] -> MLP -> frame
    ggml_tensor * onehot = nullptr;
    if (fuse) {
        onehot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_.n_prompts, Tn * B);
        ggml_set_input(onehot);
        ggml_tensor * hdn = ggml_relu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, head_.prompt_w[0], ggml_concat(ctx, x, onehot, 0)), head_.prompt_b[0]));
        x = ggml_add(ctx, ggml_mul_mat(ctx, head_.prompt_w[1], hdn), head_.prompt_b[1]);
    }
    if (head_.proj_w) x = ggml_add(ctx, ggml_mul_mat(ctx, head_.proj_w, x), head_.proj_b); // [out_dim, Tn * B]
    ggml_set_output(x);

    ggml_cgraph * gf = gr_.graph(x);
    for (ggml_tensor * t : stores) ggml_build_forward_expand(gf, t);
    gr_.alloc(gf);
    graphs_[key] = {key, gr_.generation(key), ++calls_, gf, mel_in, mask, slots, k_rows, v_rows, pos_ids,
                    {sub_mask[0], sub_mask[1]}, onehot, x};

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

void FastConformer::forward(const std::vector<FastConformerInput> & items, std::vector<float> & out, int n_chunks) {
    metrics::Span span("encoder");
    const FastConformerParams & p = p_;
    const int64_t L = p.left_context, T = p.chunk_enc(), kv = L + T, S = max_slots_, B = int64_t(items.size());
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, blocks = kv / T;
    const int64_t N = n_chunks, Tn = T * N, KV = kv + Tn, W = std::min(N, blocks);

    if (B < 1 || B > max_batch_) {
        throw std::logic_error(model_ + ": encoder batch of " + std::to_string(B) + " items, the encoder takes " +
                                 std::to_string(max_batch_));
    }
    if (N < 1) throw std::logic_error(model_ + ": encoder call of " + std::to_string(N) + " chunks");
    std::vector<bool> taken(size_t(S), false);
    for (const FastConformerInput & item : items) {
        if (item.slot < 0 || item.slot >= S) {
            throw std::logic_error(model_ + ": slot " + std::to_string(item.slot) + " outside the encoder's " +
                                     std::to_string(S) + " slots");
        }
        if (taken[size_t(item.slot)]) {
            throw std::logic_error(model_ + ": slot " + std::to_string(item.slot) + " is in the encoder batch twice");
        }
        taken[size_t(item.slot)] = true;
    }
    const bool fuse = items[0].prompt >= 0 && head_.prompt_w[0];
    for (const FastConformerInput & item : items) {
        if ((item.prompt >= 0) != (items[0].prompt >= 0)) {
            throw std::logic_error(model_ + ": items with and without a language prompt in one encoder batch");
        }
        if (item.prompt >= int64_t(head_.n_prompts)) {
            throw std::logic_error(model_ + ": language prompt " + std::to_string(item.prompt) + ", the model has " +
                                     std::to_string(head_.n_prompts));
        }
    }

    // one graph per shape, built and allocated once
    const uint64_t key = kPrecomputeKey + 1 + ((uint64_t(N) * uint64_t(max_batch_ + 1) + uint64_t(B)) * 2 + (fuse ? 1 : 0));
    {
        const auto it = graphs_.find(key);
        if (it == graphs_.end() || it->second.generation != gr_.generation(key)) build(B, N, fuse, key);
    }
    Graph & graph = graphs_.at(key);
    graph.used    = ++calls_;
    ggml_cgraph * gf     = graph.gf;
    ggml_tensor * mel_in = graph.mel_in, * mask = graph.mask, * slots = graph.slots;
    ggml_tensor * onehot = graph.onehot, * result = graph.out;

    const size_t mel_bytes = size_t(p.n_mels) * size_t(p.chunk_mel()) * sizeof(float);
    const size_t mel_step  = size_t(p.n_mels) * size_t(p.chunk_frames()); // floats from a chunk to the next
    std::vector<float>   m(size_t(KV * Tn * B), 0.0f);
    std::vector<int32_t> ids(static_cast<size_t>(B));
    std::vector<int32_t> kr(size_t(H * W * B)), vr(size_t(d * W * B)), pos(size_t(KV * B));
    std::vector<float>   oh(onehot ? size_t(head_.n_prompts) * size_t(Tn * B) : 0, 0.0f);
    std::vector<float>   sub[2];
    for (int stage = 0; stage < 2; ++stage) sub[stage].assign(size_t(ggml_nelements(graph.sub_mask[stage])), 1.0f);
    for (int64_t b = 0; b < B; ++b) {
        const FastConformerInput & item = items[size_t(b)];
        if (item.first) {
            // the first_pad() zero frames are half as many after each stage
            for (int stage = 0; stage < 2; ++stage) {
                const int64_t frames = graph.sub_mask[stage]->ne[1], zeros = p.first_pad() >> (stage + 1);
                std::fill_n(sub[stage].begin() + std::ptrdiff_t(b * N * frames), zeros, 0.0f);
            }
        }
        for (int64_t c = 0; c < N; ++c) {
            ggml_backend_tensor_set(mel_in, item.mel + size_t(c) * mel_step, size_t(b * N + c) * mel_bytes, mel_bytes);
        }
        // the call's chunks go to ring blocks `at`, at + 1, ..: block `at` is the ring's oldest
        const int64_t at = block_[size_t(item.slot)];
        block_[size_t(item.slot)] = int((at + N) % blocks);
        // NeMo's warm-up rule: the first left_context - cache_filled cache rows are not real frames yet
        const int64_t empty = std::max<int64_t>(0, L - item.cache_filled);
        ids[size_t(b)] = item.slot;
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                const int64_t block = (at + N - W + w) % blocks;
                kr[size_t((b * H + h) * W + w)] = int32_t((item.slot * H + h) * blocks + block);
                for (int64_t i = 0; i < dk; ++i) {
                    vr[size_t(((b * H + h) * dk + i) * W + w)] = int32_t(((item.slot * H + h) * dk + i) * blocks + block);
                }
            }
        }
        // Key j is `age` frames into [the ring, oldest first | the call's frames]; the frames
        // of the last left_context start at T, after the block the call overwrites first.
        for (int64_t j = 0; j < KV; ++j) {
            const int64_t age = j < kv ? ((j - at * T) % kv + kv) % kv : j;
            pos[size_t(b * KV + j)] = int32_t(b * KV + age);
            // chunk c attends to the left_context frames before it and to itself
            for (int64_t c = 0; c < N; ++c) {
                if (age >= (c + 1) * T && age < (c + 1) * T + kv && age >= T + empty) continue;
                for (int64_t i = 0; i < T; ++i) m[size_t((b * Tn + c * T + i) * KV + j)] = -1e9f;
            }
        }
        if (onehot) {
            for (int64_t t = 0; t < Tn; ++t) oh[size_t(b * Tn + t) * head_.n_prompts + size_t(item.prompt)] = 1.0f;
        }
    }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(slots, ids.data(), 0, ggml_nbytes(slots));
    ggml_backend_tensor_set(graph.k_rows, kr.data(), 0, ggml_nbytes(graph.k_rows));
    ggml_backend_tensor_set(graph.v_rows, vr.data(), 0, ggml_nbytes(graph.v_rows));
    ggml_backend_tensor_set(graph.pos_ids, pos.data(), 0, ggml_nbytes(graph.pos_ids));
    for (int stage = 0; stage < 2; ++stage) {
        ggml_backend_tensor_set(graph.sub_mask[stage], sub[stage].data(), 0, ggml_nbytes(graph.sub_mask[stage]));
    }
    if (onehot) ggml_backend_tensor_set(onehot, oh.data(), 0, ggml_nbytes(onehot));
    gr_.compute(gf);

    out.resize(size_t(out_dim_) * size_t(Tn * B));
    ggml_backend_tensor_get(result, out.data(), 0, ggml_nbytes(result));
}

} // namespace vwedjat::layers
