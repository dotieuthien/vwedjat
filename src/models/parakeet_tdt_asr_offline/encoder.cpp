// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from parakeet.cpp:
// Copyright (c) 2025 Jason Ni
// Licensed under the MIT License.
//
// Modified for vwedjat.
//
// FastConformer encoder over whole utterances: conv subsampling (x subsampling) ->
// n_layer conformer blocks (FF/2, rel-pos MHSA over the utterance, conv module with a
// BatchNorm, FF/2, LN) -> joint.enc. A batch is padded to its longest utterance; the
// padding is zeroed where a convolution would read it and masked in the attention.

#include "models/parakeet_tdt_asr_offline/parakeet_tdt_asr_offline.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat::parakeet_tdt_asr_offline {

int64_t Params::enc_frames(int64_t n_mel_frames) const {
    int64_t n = n_mel_frames;
    for (uint32_t s = subsampling; s > 1; s /= 2) n = halved(n);
    return n;
}

int64_t Params::sub_bins() const {
    return enc_frames(n_mels);
}

std::vector<float> rel_pos_encoding(int64_t d, int64_t max_len) {
    // float32 throughout, as transformers' relative positional encodings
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

// Columns of 2 n + 1 rows, read as columns of 2 n rows, move column i down by i + 1.
ggml_tensor * rel_shift(ggml_context * ctx, ggml_tensor * scores) {
    const int64_t n = scores->ne[1], stride = 2 * n;
    if (scores->ne[0] != stride + 1) {
        throw std::logic_error("parakeet-tdt-asr-offline: rel_shift of " + std::to_string(scores->ne[0]) + " positions, expected " +
                               std::to_string(stride + 1) + " for " + std::to_string(n) + " frames");
    }
    const size_t es = ggml_element_size(scores);
    return ggml_view_3d(ctx, scores, n, n, scores->ne[2], size_t(stride) * es, scores->nb[2], size_t(n) * es);
}

BatchNormFold fold_batch_norm(const std::vector<float> & weight, const std::vector<float> & bias,
                              const std::vector<float> & mean, const std::vector<float> & var, float eps) {
    const size_t n = weight.size();
    if (bias.size() != n || mean.size() != n || var.size() != n) {
        throw std::logic_error("fold_batch_norm: " + std::to_string(n) + " weights, " + std::to_string(bias.size()) +
                               " biases, " + std::to_string(mean.size()) + " means, " + std::to_string(var.size()) + " variances");
    }
    BatchNormFold f;
    f.scale.resize(n);
    f.shift.resize(n);
    for (size_t j = 0; j < n; ++j) {
        f.scale[j] = weight[j] / std::sqrt(var[j] + eps);
        f.shift[j] = bias[j] - mean[j] * f.scale[j];
    }
    return f;
}

// Tensor names are the NeMo module paths, as the GGUF converter writes them; other
// checkpoints are renamed to them (hf_tensor_names()).
EncoderWeights EncoderWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t d = p.n_embd, ff = p.n_ff, c = p.sub_channels;
    EncoderWeights w;

    // subsampling: conv 3x3 -> [dw 3x3, pw 1x1] x 2, each 3x3 with stride 2, then a linear
    const char *  ids[5]      = {"0", "2", "3", "5", "6"};
    const int64_t shape[5][4] = {{3, 3, 1, c}, {3, 3, 1, c}, {1, 1, c, c}, {3, 3, 1, c}, {1, 1, c, c}};
    for (int i = 0; i < 5; ++i) {
        const std::string pre = std::string("encoder.pre_encode.conv.") + ids[i];
        w.sub_conv_w[i] = ml.require(pre + ".weight", {shape[i][0], shape[i][1], shape[i][2], shape[i][3]});
        w.sub_conv_b[i] = ml.require(pre + ".bias", {c});
    }
    w.sub_out_w = ml.require("encoder.pre_encode.out.weight", {c * p.sub_bins(), d});
    w.sub_out_b = ml.require("encoder.pre_encode.out.bias", {d});
    // computed; NVIDIA's GGUF also stores it
    // One position more at each end than an utterance of pos_emb_max frames is apart: the
    // attention scores those two as well, where the relative shift wants a row (forward()).
    w.pos_emb   = ml.computed("encoder.pos_enc.pe", {d, 2 * int64_t(p.pos_emb_max) + 1}, rel_pos_encoding(d, int64_t(p.pos_emb_max) + 1));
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
        // The depthwise conv reads frames of n_embd channels as they lie in the activations
        // (channels innermost), which takes a kernel laid out the same way: tap k of channel
        // c at k * n_embd + c.
        {
            const int64_t K = p.conv_kernel;
            const std::vector<float> taps = ml.read_host(pre + "conv.depthwise_conv.weight", {K, 1, d});
            std::vector<float> by_channel(taps.size());
            for (int64_t c = 0; c < d; ++c) {
                for (int64_t k = 0; k < K; ++k) by_channel[size_t(k * d + c)] = taps[size_t(c * K + k)];
            }
            L.dw = ml.computed(pre + "conv.depthwise_conv.weight_by_channel", {d, 1, K, 1}, std::move(by_channel));
        }
        // The BatchNorm of inference, as a scale and a shift per channel; eps is
        // torch.nn.BatchNorm1d's default
        {
            const std::string bn = pre + "conv.batch_norm.";
            BatchNormFold f = fold_batch_norm(ml.read_host(bn + "weight", {d}), ml.read_host(bn + "bias", {d}),
                                              ml.read_host(bn + "running_mean", {d}), ml.read_host(bn + "running_var", {d}), 1e-5f);
            L.bn_scale = ml.computed(bn + "scale", {d}, std::move(f.scale));
            L.bn_shift = ml.computed(bn + "shift", {d}, std::move(f.shift));
            ml.ignore_prefix(bn + "num_batches_tracked"); // a training counter, in PyTorch checkpoints
        }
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

ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), w), b);
}

ggml_tensor * feed_forward(ggml_context * ctx, ggml_tensor * x, ggml_tensor * up, ggml_tensor * down) {
    return ggml_mul_mat(ctx, down, ggml_silu(ctx, ggml_mul_mat(ctx, up, x)));
}

// conv 2D + bias; a stride-2 conv (kernel 3) pads one zero on each side of both axes
ggml_tensor * conv2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, bool depthwise, int stride) {
    const int p = stride == 2 ? 1 : 0;
    // The one-node depthwise conv: ggml_conv_2d_dw() multiplies the kernel with F16 columns,
    // which CUDA only does for an F16 kernel; an F32 kernel would send that product to the CPU.
    ggml_tensor * y = depthwise ? ggml_conv_2d_dw_direct(ctx, w, x, stride, stride, p, p, 1, 1)
                                : ggml_conv_2d(ctx, w, x, stride, stride, p, p, 1, 1);
    return ggml_add(ctx, y, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
}

// linear_pos of `rows` positions, per head: [dk, rows, H]
ggml_tensor * project(ggml_context * ctx, ggml_tensor * linear_pos, ggml_tensor * positions, int64_t dk, int64_t H) {
    ggml_tensor * pos = ggml_mul_mat(ctx, linear_pos, positions); // [d, rows]
    return ggml_permute(ctx, ggml_reshape_3d(ctx, pos, dk, H, positions->ne[1]), 0, 2, 1, 3);
}

// GraphRunner keys: the graph of a call, and the one that projects the positions
constexpr uint64_t kCallKey = 0, kPositionsKey = 1;

} // namespace

Encoder::Encoder(const Shared & s, GraphRunner & gr, int64_t position_frames)
    : s_(s), gr_(gr), position_frames_(std::min<int64_t>(position_frames, s.p.pos_emb_max)) {
    if (position_frames_ > 0) project_positions();
}

Encoder::~Encoder() {
    free_positions();
}

void Encoder::free_positions() {
    if (positions_buf_) ggml_backend_buffer_free(positions_buf_);
    if (positions_ctx_) ggml_free(positions_ctx_);
    positions_buf_ = nullptr;
    positions_ctx_ = nullptr;
    positions_.clear();
}

void Encoder::project_positions() {
    const Params & p = s_.p;
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, rows = 2 * position_frames_ + 1;
    ggml_init_params params = {ggml_tensor_overhead() * p.n_layer, nullptr, /*no_alloc =*/ true};
    positions_ctx_ = ggml_init(params);
    for (uint32_t l = 0; l < p.n_layer; ++l) positions_.push_back(ggml_new_tensor_3d(positions_ctx_, GGML_TYPE_F32, dk, rows, H));
    positions_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(positions_ctx_, ggml_backend_dev_buffer_type(gr_.device()));
    if (!positions_buf_) {
        free_positions();
        throw std::runtime_error("parakeet-tdt-asr-offline: cannot allocate the positions of " + std::to_string(position_frames_) +
                                 " frames on " + ggml_backend_dev_name(gr_.device()));
    }
    try {
        ggml_context * ctx = gr_.begin(kPositionsKey, 64 + 16 * size_t(p.n_layer));
        ggml_tensor *  pe  = s_.enc.pos_emb; // row r: relative position pos_emb_max - r
        ggml_tensor *  win = ggml_view_2d(ctx, pe, d, rows, pe->nb[1], size_t(int64_t(p.pos_emb_max) - position_frames_) * pe->nb[1]);
        ggml_cgraph *  gf  = nullptr;
        for (uint32_t l = 0; l < p.n_layer; ++l) {
            ggml_tensor * store = ggml_cpy(ctx, project(ctx, s_.enc.layers[l].pos, win, dk, H), positions_[l]);
            if (!gf) gf = gr_.graph(store);
            else     ggml_build_forward_expand(gf, store);
        }
        gr_.alloc(gf);
        gr_.compute(gf);
        gr_.release(kPositionsKey); // run once
    } catch (...) {
        free_positions();
        throw;
    }
}

void Encoder::forward(const std::vector<const std::vector<float> *> & mel, std::vector<std::vector<float>> & out) {
    metrics::Span span("encoder");
    const Params & p = s_.p;
    const EncoderWeights & w = s_.enc;
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, K = p.conv_kernel, B = int64_t(mel.size());
    if (B < 1) throw std::logic_error("parakeet-tdt-asr-offline: encoder batch of 0 utterances");

    // frames of each utterance: mel, after each of the first two stride-2 stages, encoder
    std::vector<int64_t> n_mel(static_cast<size_t>(B)), n1(static_cast<size_t>(B)), n2(static_cast<size_t>(B)),
        n_enc(static_cast<size_t>(B));
    int64_t Tm = 0;
    for (int64_t b = 0; b < B; ++b) {
        const size_t size = mel[size_t(b)]->size();
        if (size == 0 || size % p.n_mels != 0) {
            throw std::logic_error("parakeet-tdt-asr-offline: " + std::to_string(size) + " mel floats, not frames of " +
                                   std::to_string(p.n_mels));
        }
        n_mel[size_t(b)] = int64_t(size / p.n_mels);
        n1[size_t(b)]    = Params::halved(n_mel[size_t(b)]);
        n2[size_t(b)]    = Params::halved(n1[size_t(b)]);
        n_enc[size_t(b)] = p.enc_frames(n_mel[size_t(b)]);
        Tm = std::max(Tm, n_mel[size_t(b)]);
    }
    const int64_t T1 = Params::halved(Tm), T2 = Params::halved(T1), T = p.enc_frames(Tm);
    if (T > int64_t(p.pos_emb_max)) {
        throw std::runtime_error("parakeet-tdt-asr-offline: an utterance of " + std::to_string(T) + " encoder frames, the model takes " +
                                 std::to_string(p.pos_emb_max));
    }
    bool padded = false;
    for (int64_t b = 0; b < B; ++b) padded = padded || n_mel[size_t(b)] != Tm;

    const bool projected = T <= position_frames_; // its positions are on the device

    // room for every tensor of the graph: ggml aborts past the limit
    ggml_context * ctx = gr_.begin(kCallKey, 512 + 224 * size_t(p.n_layer));

    ggml_tensor * mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, p.n_mels, Tm, 1, B);
    ggml_set_input(mel_in);
    // With utterances of several lengths, three kinds of mask (1 on an utterance's frames, 0
    // past its end; the attention's is 0 and -1e9):
    //   - after each of the first two stride-2 stages, so that the next one reads zeros past
    //     the end of an utterance, as it does when the utterance is alone
    //   - on the keys of the attention
    //   - before the depthwise conv of each conformer block
    ggml_tensor * sub_mask[2] = {nullptr, nullptr}, * key_mask = nullptr, * frame_mask = nullptr;
    if (padded) {
        sub_mask[0] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, T1, 1, B);
        sub_mask[1] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, T2, 1, B);
        key_mask    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T, T, 1, B);
        frame_mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T * B);
        for (ggml_tensor * t : {sub_mask[0], sub_mask[1], key_mask, frame_mask}) ggml_set_input(t);
    }
    auto masked = [&](ggml_tensor * t, ggml_tensor * mask) { return mask ? ggml_mul(ctx, t, mask) : t; };

    // subsampling; conv input is (W = mel bin, H = frame, C, N = batch)
    ggml_tensor * x = mel_in;
    x = masked(ggml_relu(ctx, conv2d(ctx, x, w.sub_conv_w[0], w.sub_conv_b[0], false, 2)), sub_mask[0]);
    x = conv2d(ctx, x, w.sub_conv_w[1], w.sub_conv_b[1], true, 2);
    x = masked(ggml_relu(ctx, conv2d(ctx, x, w.sub_conv_w[2], w.sub_conv_b[2], false, 1)), sub_mask[1]);
    x = conv2d(ctx, x, w.sub_conv_w[3], w.sub_conv_b[3], true, 2);
    x = ggml_relu(ctx, conv2d(ctx, x, w.sub_conv_w[4], w.sub_conv_b[4], false, 1));
    if (x->ne[1] != T) {
        throw std::logic_error("parakeet-tdt-asr-offline: subsampling gave " + std::to_string(x->ne[1]) + " frames, expected " +
                               std::to_string(T));
    }
    // (bins, frames, channels, batch) -> (bins * channels, frames * batch): bins innermost, as NeMo's view(b, t, c * f)
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    x = ggml_reshape_2d(ctx, x, x->ne[0] * x->ne[1], T * B);
    x = ggml_add(ctx, ggml_mul_mat(ctx, w.sub_out_w, x), w.sub_out_b);
    if (p.xscaling) x = ggml_scale(ctx, x, std::sqrt(float(d)));

    // The positions an utterance of T frames can be apart are T - 1 .. -(T - 1). The rows of
    // the table around position 0 for T .. -T: with those two more, the position scores have
    // the rows the relative shift needs, and it pads nothing. It reads neither.
    const int64_t P   = 2 * T + 1;
    ggml_tensor * pe  = w.pos_emb; // row r: relative position pos_emb_max - r
    ggml_tensor * win = projected ? nullptr : ggml_view_2d(ctx, pe, d, P, pe->nb[1], size_t(int64_t(p.pos_emb_max) - T) * pe->nb[1]);

    // B is the batch. Activations are [d, T * B]: the frames of utterance b are columns b * T .. b * T + T - 1.
    const float scale = 1.0f / std::sqrt(float(dk));
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        const ConformerLayer & Lw = w.layers[l];

        // FF1 (half step)
        ggml_tensor * res = x;
        ggml_tensor * h   = feed_forward(ctx, layer_norm(ctx, res, Lw.ff1_norm_w, Lw.ff1_norm_b), Lw.ff1_up, Lw.ff1_down);
        res = ggml_add(ctx, res, ggml_scale(ctx, h, 0.5f));

        // MHSA with relative positions, every frame of an utterance over all its frames
        {
            ggml_tensor * xn = layer_norm(ctx, res, Lw.att_norm_w, Lw.att_norm_b);
            ggml_tensor * q  = ggml_mul_mat(ctx, Lw.q, xn);
            // per head, the way the products below read them: K as [dk, frames], V as [frames, dk].
            // K and Q stay views: the product and the additions read them through their strides.
            ggml_tensor * k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, Lw.k, xn), dk, H, T, B);
            ggml_tensor * v = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, Lw.v, xn), dk, H, T, B);
            k = ggml_permute(ctx, k, 0, 2, 1, 3);                 // [dk, T, H, B]
            v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [T, dk, H, B]

            ggml_tensor * q_p = ggml_permute(ctx, ggml_reshape_4d(ctx, q, dk, H, T, B), 0, 2, 1, 3); // [dk, T, H, B]
            ggml_tensor * qu  = ggml_add(ctx, q_p, ggml_reshape_3d(ctx, Lw.pos_bias_u, dk, 1, H));
            ggml_tensor * qv  = ggml_add(ctx, q_p, ggml_reshape_3d(ctx, Lw.pos_bias_v, dk, 1, H));

            // [dk, P, H]: the rows of the projected positions around position 0, or this call's own
            ggml_tensor * stored = projected ? positions_[l] : nullptr;
            ggml_tensor * pos    = stored ? ggml_view_3d(ctx, stored, dk, P, H, stored->nb[1], stored->nb[2],
                                                         size_t(position_frames_ - T) * stored->nb[1])
                                          : ggml_cont(ctx, project(ctx, Lw.pos, win, dk, H));

            ggml_tensor * ac = ggml_mul_mat(ctx, k, qu);   // [T keys, T frames, H, B] content
            ggml_tensor * bd = ggml_mul_mat(ctx, pos, qv); // [P, T, H, B] position: row r is T - r frames back
            // heads and utterances shift alike: key j of frame i gets the score of position i - j.
            // The shifted scores stay a view, which the addition reads.
            bd = rel_shift(ctx, ggml_reshape_3d(ctx, bd, P, T, H * B));

            ggml_tensor * scores = ggml_add(ctx, ggml_reshape_3d(ctx, ac, T, T, H * B), bd);
            scores = ggml_scale(ctx, ggml_reshape_4d(ctx, scores, T, T, H, B), scale);
            if (key_mask) scores = ggml_add(ctx, scores, key_mask);
            ggml_tensor * attn = ggml_soft_max(ctx, scores);

            ggml_tensor * heads = ggml_mul_mat(ctx, v, attn);              // [dk, T, H, B]
            heads = ggml_cont(ctx, ggml_permute(ctx, heads, 0, 2, 1, 3));  // [dk, H, T, B]
            res = ggml_add(ctx, res, ggml_mul_mat(ctx, Lw.out, ggml_reshape_2d(ctx, heads, d, T * B)));
        }

        // conv module: pointwise + GLU, depthwise over the utterance (zeros around it), BatchNorm, SiLU, pointwise
        {
            ggml_tensor * xn = layer_norm(ctx, res, Lw.conv_norm_w, Lw.conv_norm_b);
            // The two halves of the pointwise conv as a product each, with the rows of the
            // weight they take: the same work as one product, and no half is cut out of a result.
            ggml_tensor * a  = ggml_mul_mat(ctx, ggml_view_2d(ctx, Lw.pw1, d, d, Lw.pw1->nb[1], 0), xn);
            ggml_tensor * g  = ggml_mul_mat(ctx, ggml_view_2d(ctx, Lw.pw1, d, d, Lw.pw1->nb[1], size_t(d) * Lw.pw1->nb[1]), xn);
            ggml_tensor * glu = masked(ggml_mul(ctx, a, ggml_sigmoid(ctx, g)), frame_mask);           // [d, T * B]

            // As a 2-D depthwise conv of height 1: that op is one node with a batch axis, where
            // ggml_conv_1d_dw() expands the input into columns and multiplies them with the kernel.
            // It takes the frames as they lie, channels innermost, when it is handed that layout as
            // a permuted view (and the kernel likewise), and returns its result the same way.
            ggml_tensor * frames = ggml_permute(ctx, ggml_reshape_4d(ctx, glu, d, T, 1, B), 2, 0, 1, 3); // [T, 1, d, B]
            ggml_tensor * dw = ggml_conv_2d_dw_direct(ctx, ggml_permute(ctx, Lw.dw, 3, 2, 0, 1), frames, 1, 1, int((K - 1) / 2), 0, 1, 1);
            dw = ggml_reshape_2d(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3), d, T * B);                   // [d, T * B]
            dw = ggml_silu(ctx, ggml_add(ctx, ggml_mul(ctx, dw, Lw.bn_scale), Lw.bn_shift));
            res = ggml_add(ctx, res, ggml_mul_mat(ctx, Lw.pw2, dw));
        }

        // FF2 (half step), output norm
        h   = feed_forward(ctx, layer_norm(ctx, res, Lw.ff2_norm_w, Lw.ff2_norm_b), Lw.ff2_up, Lw.ff2_down);
        res = ggml_add(ctx, res, ggml_scale(ctx, h, 0.5f));
        x   = layer_norm(ctx, res, Lw.out_norm_w, Lw.out_norm_b);
    }

    ggml_tensor * proj = ggml_add(ctx, ggml_mul_mat(ctx, s_.dec.joint_enc_w, x), s_.dec.joint_enc_b); // [joint_dim, T * B]
    ggml_set_output(proj);
    ggml_cgraph * gf = gr_.graph(proj);
    gr_.alloc(gf);

    {
        std::vector<float> m(size_t(p.n_mels) * size_t(Tm * B), 0.0f); // zeros past the end of an utterance
        for (int64_t b = 0; b < B; ++b) {
            std::copy(mel[size_t(b)]->begin(), mel[size_t(b)]->end(), m.begin() + std::ptrdiff_t(size_t(p.n_mels) * size_t(b * Tm)));
        }
        ggml_backend_tensor_set(mel_in, m.data(), 0, ggml_nbytes(mel_in));
    }
    if (padded) {
        std::vector<float> m1(size_t(T1 * B), 0.0f), m2(size_t(T2 * B), 0.0f), frames(size_t(T * B), 0.0f);
        std::vector<float> keys(size_t(T * T * B), 0.0f);
        for (int64_t b = 0; b < B; ++b) {
            std::fill_n(m1.begin() + b * T1, n1[size_t(b)], 1.0f);
            std::fill_n(m2.begin() + b * T2, n2[size_t(b)], 1.0f);
            std::fill_n(frames.begin() + b * T, n_enc[size_t(b)], 1.0f);
            for (int64_t i = 0; i < T; ++i) { // frame i, its keys from the utterance's end on
                std::fill(keys.begin() + (b * T + i) * T + n_enc[size_t(b)], keys.begin() + (b * T + i + 1) * T, -1e9f);
            }
        }
        ggml_backend_tensor_set(sub_mask[0], m1.data(), 0, ggml_nbytes(sub_mask[0]));
        ggml_backend_tensor_set(sub_mask[1], m2.data(), 0, ggml_nbytes(sub_mask[1]));
        ggml_backend_tensor_set(frame_mask, frames.data(), 0, ggml_nbytes(frame_mask));
        ggml_backend_tensor_set(key_mask, keys.data(), 0, ggml_nbytes(key_mask));
    }
    gr_.compute(gf);

    const size_t J = p.joint_dim;
    std::vector<float> all(J * size_t(T * B));
    ggml_backend_tensor_get(proj, all.data(), 0, ggml_nbytes(proj));
    out.resize(size_t(B));
    for (int64_t b = 0; b < B; ++b) {
        const auto from = all.begin() + std::ptrdiff_t(J * size_t(b * T));
        out[size_t(b)].assign(from, from + std::ptrdiff_t(J * size_t(n_enc[size_t(b)])));
    }
}

} // namespace vwedjat::parakeet_tdt_asr_offline
