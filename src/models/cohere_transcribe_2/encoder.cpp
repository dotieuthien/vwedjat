// SPDX-FileCopyrightText: Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat: several utterances per graph, padded to the longest and masked, and
// the batch norm folded into the depthwise convolution.
//
// Convolutional subsampling (8x in time), a macaron conformer with rotary positions and
// normalized queries and keys, and the projector to the decoder's width.
//
// Activations are [channels, frames, batch]; the 2D convolutions see (mel bin, frame,
// channel, batch).

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::cohere_transcribe_2 {

namespace {

constexpr float kBatchNormEps = 1e-5f; // torch.nn.BatchNorm1d's default, not in config.json

// row `layer` of a tensor that holds one of every layer
ggml_tensor * of_layer(ggml_context * ctx, ggml_tensor * t, uint32_t layer) {
    return ggml_view_1d(ctx, t, t->ne[0], size_t(layer) * t->nb[1]);
}

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), weight);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
}

} // namespace

EncoderWeights EncoderWeights::declare(ModelLoader & ml, const Params & p) {
    EncoderWeights w;
    const int64_t d = p.enc_embd, C = p.sub_channels, K = p.conv_kernel, L = p.enc_layers;
    const auto to_f32 = [&](const std::string & name, const std::vector<int64_t> & shape) {
        return ml.computed(name + ".f32", shape, ml.read_host(name, shape));
    };
    const auto layer = [](int64_t l) { return "encoder.layers." + std::to_string(l) + "."; };
    const auto stacked = [&](const std::string & name, int64_t n) {
        std::vector<float> all;
        for (int64_t l = 0; l < L; ++l) {
            const std::vector<float> one = ml.read_host(layer(l) + name, {n});
            all.insert(all.end(), one.begin(), one.end());
        }
        return ml.computed("encoder.layers." + name, {n, L}, std::move(all));
    };

    const char * const ids[5] = {"0", "2", "3", "5", "6"}; // the convolutions of an nn.Sequential
    for (int i = 0; i < 5; ++i) {
        const std::string n = std::string("encoder.pre_encode.conv.") + ids[i];
        const bool pointwise = i == 2 || i == 4;
        w.sub_w[i] = to_f32(n + ".weight", pointwise ? std::vector<int64_t>{1, 1, C, C} : std::vector<int64_t>{3, 3, 1, C});
        w.sub_b[i] = to_f32(n + ".bias", {C});
    }
    w.sub_out_w = ml.require("encoder.pre_encode.out.weight", {C * (p.n_mels / 8), d});
    w.sub_out_b = to_f32("encoder.pre_encode.out.bias", {d});

    std::vector<float> dw_w, dw_b;
    for (int64_t l = 0; l < L; ++l) {
        const std::string n = layer(l);
        EncoderLayerWeights Lw;
        for (int f = 0; f < 2; ++f) {
            const std::string ff = n + "feed_forward" + std::to_string(f + 1) + ".";
            Lw.ff[f].gate = ml.require(ff + "gate_proj.weight", {d, p.enc_ff});
            Lw.ff[f].up   = ml.require(ff + "up_proj.weight", {d, p.enc_ff});
            Lw.ff[f].down = ml.require(ff + "down_proj.weight", {p.enc_ff, d});
        }
        Lw.q   = ml.require(n + "self_attn.linear_q.weight", {d, d});
        Lw.k   = ml.require(n + "self_attn.linear_k.weight", {d, d});
        Lw.v   = ml.require(n + "self_attn.linear_v.weight", {d, d});
        Lw.o   = ml.require(n + "self_attn.linear_out.weight", {d, d});
        Lw.pw1 = ml.require(n + "conv.pointwise_conv1.weight", {d, 2 * d});
        Lw.pw2 = ml.require(n + "conv.pointwise_conv2.weight", {d, d});
        w.layers.push_back(Lw);

        // y = (conv(x) - mean) / sqrt(var + eps) * weight + bias, as one convolution
        std::vector<float> cw = ml.read_host(n + "conv.depthwise_conv.weight", {K, 1, d});
        std::vector<float> cb = ml.read_host(n + "conv.depthwise_conv.bias", {d});
        const std::vector<float> weight = ml.read_host(n + "conv.batch_norm.weight", {d});
        const std::vector<float> bias   = ml.read_host(n + "conv.batch_norm.bias", {d});
        const std::vector<float> mean   = ml.read_host(n + "conv.batch_norm.running_mean", {d});
        const std::vector<float> var    = ml.read_host(n + "conv.batch_norm.running_var", {d});
        ml.ignore_prefix(n + "conv.batch_norm.num_batches_tracked");
        for (int64_t c = 0; c < d; ++c) {
            const size_t i = size_t(c);
            const float scale = weight[i] / std::sqrt(var[i] + kBatchNormEps);
            for (int64_t k = 0; k < K; ++k) cw[size_t(c * K + k)] *= scale;
            cb[i] = (cb[i] - mean[i]) * scale + bias[i];
        }
        dw_w.insert(dw_w.end(), cw.begin(), cw.end());
        dw_b.insert(dw_b.end(), cb.begin(), cb.end());
    }
    w.dw_w = ml.computed("encoder.layers.conv.depthwise.weight", {K * d, L}, std::move(dw_w));
    w.dw_b = ml.computed("encoder.layers.conv.depthwise.bias", {d, L}, std::move(dw_b));
    for (int f = 0; f < 2; ++f) {
        const std::string ff = "feed_forward" + std::to_string(f + 1);
        w.ff_norm[f] = stacked("norm_" + ff + ".weight", d);
        w.gate_b[f]  = stacked(ff + ".gate_proj.bias", p.enc_ff);
        w.up_b[f]    = stacked(ff + ".up_proj.bias", p.enc_ff);
        w.down_b[f]  = stacked(ff + ".down_proj.bias", d);
    }
    w.att_norm  = stacked("norm_self_att.weight", d);
    w.q_norm    = stacked("self_attn.q_norm.weight", d / p.enc_heads);
    w.k_norm    = stacked("self_attn.k_norm.weight", d / p.enc_heads);
    w.o_b       = stacked("self_attn.linear_out.bias", d);
    w.conv_norm = stacked("norm_conv.weight", d);
    w.pw1_b     = stacked("conv.pointwise_conv1.bias", 2 * d);
    w.pw2_b     = stacked("conv.pointwise_conv2.bias", d);
    w.out_norm  = to_f32("encoder.final_norm.weight", {d});
    w.bridge    = ml.require("transf_decoder._decoder.encoder_bridge.weight", {d, p.dec_embd});
    return w;
}

// Each output equals that of its utterance alone, because every op that mixes frames sees
// only the utterance's own: the convolutions read zeros past its end, the padding they have
// alone, and attention masks the keys past it.
void Encoder::forward(const std::vector<std::vector<float>> & fbank, std::vector<std::vector<float>> & out) {
    metrics::Span span("encoder");
    const Params & p = s_.p;
    const EncoderWeights & w = s_.enc;
    out.assign(fbank.size(), {});

    std::vector<size_t>  run;  // the utterances that have frames
    std::vector<int64_t> n;    // their mel frames
    int64_t N = 0;
    for (size_t i = 0; i < fbank.size(); ++i) {
        if (fbank[i].empty()) continue;
        if (fbank[i].size() % p.n_mels != 0) {
            throw std::logic_error("cohere-transcribe-2: " + std::to_string(fbank[i].size()) + " features, not frames of " +
                                   std::to_string(p.n_mels));
        }
        run.push_back(i);
        n.push_back(int64_t(fbank[i].size() / p.n_mels));
        N = std::max(N, n.back());
    }
    if (run.empty()) return;
    const int64_t B = int64_t(run.size()), d = p.enc_embd, H = p.enc_heads, dk = d / H, K = p.conv_kernel, C = p.sub_channels;
    const bool padded = std::any_of(n.begin(), n.end(), [&](int64_t f) { return f != N; });

    ggml_context * ctx = gr_.begin();
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> inputs;
    const auto input = [&](ggml_tensor * t, std::vector<float> data) {
        ggml_set_input(t);
        inputs.emplace_back(t, std::move(data));
        return t;
    };
    std::vector<std::pair<std::string, ggml_tensor *>> traced;
    const auto tap = [&](const std::string & name, ggml_tensor * t) {
        if (!trace) return;
        ggml_set_output(t);
        traced.emplace_back(name, t);
    };
    // the frames of each utterance after `halvings` convolutions of stride 2
    const auto lengths = [&](int halvings) {
        std::vector<int64_t> len = n;
        for (int64_t & l : len) {
            for (int i = 0; i < halvings; ++i) l = (l + 1) / 2;
        }
        return len;
    };
    // x [bins, T, C, B] with zeros past the end of each utterance
    const auto mask_frames = [&](ggml_tensor * x, int halvings) {
        if (!padded) return x;
        const std::vector<int64_t> len = lengths(halvings);
        const int64_t T = x->ne[1];
        std::vector<float> m(size_t(T * B), 0.0f);
        for (int64_t b = 0; b < B; ++b) std::fill_n(m.begin() + b * T, len[size_t(b)], 1.0f);
        return ggml_mul(ctx, x, input(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, T, 1, B), std::move(m)));
    };
    const auto channel_bias = [&](ggml_tensor * x, ggml_tensor * b) { return ggml_add(ctx, x, ggml_reshape_3d(ctx, b, 1, 1, C)); };

    std::vector<float> mel(size_t(p.n_mels * N * B), 0.0f);
    for (int64_t b = 0; b < B; ++b) std::copy(fbank[run[size_t(b)]].begin(), fbank[run[size_t(b)]].end(), mel.begin() + b * N * p.n_mels);
    ggml_tensor * x = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, p.n_mels, N, 1, B), std::move(mel));

    // subsampling
    x = ggml_silu(ctx, channel_bias(ggml_conv_2d_direct(ctx, w.sub_w[0], x, 2, 2, 1, 1, 1, 1), w.sub_b[0]));
    for (int i = 1; i <= 2; ++i) {
        const int dw = 2 * i - 1, pw = 2 * i;
        x = channel_bias(ggml_conv_2d_dw_direct(ctx, w.sub_w[dw], mask_frames(x, i), 2, 2, 1, 1, 1, 1), w.sub_b[dw]);
        x = ggml_silu(ctx, channel_bias(ggml_conv_2d_direct(ctx, w.sub_w[pw], x, 1, 1, 0, 0, 1, 1), w.sub_b[pw]));
    }
    const int64_t T = x->ne[1];
    if (T != Params::encoder_frames(N)) {
        throw std::logic_error("cohere-transcribe-2: subsampling gave " + std::to_string(T) + " frames, expected " +
                               std::to_string(Params::encoder_frames(N)));
    }
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)); // [bins, C, T, B]: the bin innermost
    x = linear(ctx, ggml_reshape_3d(ctx, x, x->ne[0] * C, T, B), w.sub_out_w, w.sub_out_b);
    tap("subsampled", x);

    const std::vector<int64_t> len = lengths(3);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_set_input(pos);
    ggml_tensor * frames = nullptr, * keys = nullptr; // [1, T, B] 1 or 0; [T, T, 1, B] 0 or -inf
    if (padded) {
        std::vector<float> f(size_t(T * B), 0.0f), k(size_t(T * B), -INFINITY);
        for (int64_t b = 0; b < B; ++b) {
            std::fill_n(f.begin() + b * T, len[size_t(b)], 1.0f);
            std::fill_n(k.begin() + b * T, len[size_t(b)], 0.0f);
        }
        frames = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, T, B), std::move(f));
        keys   = ggml_repeat_4d(ctx, input(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T, 1, 1, B), std::move(k)), T, T, 1, B);
    }

    for (uint32_t l = 0; l < p.enc_layers; ++l) {
        const EncoderLayerWeights & Lw = w.layers[l];
        const auto row = [&](ggml_tensor * t) { return of_layer(ctx, t, l); };
        const auto feed_forward = [&](int f) { // half a step
            ggml_tensor * h    = rms_norm(ctx, x, row(w.ff_norm[f]), p.enc_eps);
            ggml_tensor * gate = ggml_silu(ctx, linear(ctx, h, Lw.ff[f].gate, row(w.gate_b[f])));
            h = linear(ctx, ggml_mul(ctx, gate, linear(ctx, h, Lw.ff[f].up, row(w.up_b[f]))), Lw.ff[f].down, row(w.down_b[f]));
            return ggml_add(ctx, x, ggml_scale(ctx, h, 0.5f));
        };
        x = feed_forward(0);

        { // self-attention; queries and keys are normalized before the rotation
            ggml_tensor * h = rms_norm(ctx, x, row(w.att_norm), p.enc_eps);
            const auto heads = [&](ggml_tensor * weight) { return ggml_reshape_4d(ctx, ggml_mul_mat(ctx, weight, h), dk, H, T, B); };
            const auto rotate = [&](ggml_tensor * t, ggml_tensor * norm) {
                t = ggml_rope_ext(ctx, rms_norm(ctx, t, row(norm), p.enc_eps), pos, nullptr, int(dk), GGML_ROPE_TYPE_NEOX, 0,
                                  p.enc_rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                return ggml_permute(ctx, t, 0, 2, 1, 3); // [dk, T, H, B]
            };
            ggml_tensor * q = rotate(heads(Lw.q), w.q_norm), * k = rotate(heads(Lw.k), w.k_norm);
            ggml_tensor * v = ggml_cont(ctx, ggml_permute(ctx, heads(Lw.v), 1, 2, 0, 3)); // [T, dk, H, B]
            ggml_tensor * attn = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), keys, 1.0f / std::sqrt(float(dk)), 0.0f);
            h = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, attn), 0, 2, 1, 3)); // [dk, H, T, B]
            x = ggml_add(ctx, x, linear(ctx, ggml_reshape_3d(ctx, h, d, T, B), Lw.o, row(w.o_b)));
        }

        { // convolution module
            ggml_tensor * h = linear(ctx, rms_norm(ctx, x, row(w.conv_norm), p.enc_eps), Lw.pw1, row(w.pw1_b)); // [2d, T, B]
            const auto half = [&](int64_t i) { return ggml_cont(ctx, ggml_view_3d(ctx, h, d, T, B, h->nb[1], h->nb[2], size_t(i * d) * h->nb[0])); };
            h = ggml_mul(ctx, half(0), ggml_sigmoid(ctx, half(1)));
            if (frames) h = ggml_mul(ctx, h, frames);
            // as a 2D depthwise convolution of height 1: [T, 1, d, B]
            h = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, h, 1, 0, 2, 3)), T, 1, d, B);
            ggml_tensor * kernel = ggml_reshape_4d(ctx, row(w.dw_w), K, 1, 1, d);
            h = ggml_conv_2d_dw_direct(ctx, kernel, h, 1, 1, int(K / 2), 0, 1, 1);
            h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, h, T, d, B), 1, 0, 2, 3)); // [d, T, B]
            h = ggml_silu(ctx, ggml_add(ctx, h, row(w.dw_b)));
            x = ggml_add(ctx, x, linear(ctx, h, Lw.pw2, row(w.pw2_b)));
        }

        x = feed_forward(1);
        tap("layer." + std::to_string(l), x);
    }
    x = ggml_mul_mat(ctx, w.bridge, rms_norm(ctx, x, w.out_norm, p.enc_eps));
    ggml_set_output(x);
    tap("projected", x);

    ggml_cgraph * gf = gr_.graph(x);
    gr_.alloc(gf);
    for (const auto & [t, data] : inputs) ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
    std::vector<int32_t> positions(static_cast<size_t>(T));
    for (int64_t t = 0; t < T; ++t) positions[size_t(t)] = int32_t(t);
    ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
    gr_.compute(gf);

    for (int64_t b = 0; b < B; ++b) {
        std::vector<float> & o = out[run[size_t(b)]];
        o.resize(size_t(len[size_t(b)] * int64_t(p.dec_embd)));
        ggml_backend_tensor_get(x, o.data(), size_t(b) * x->nb[2], o.size() * sizeof(float));
    }
    for (const auto & [name, t] : traced) {
        std::vector<float> & o = (*trace)[name];
        o.resize(size_t(ggml_nelements(t)));
        ggml_backend_tensor_get(t, o.data(), 0, ggml_nbytes(t));
    }
}

} // namespace vwedjat::cohere_transcribe_2
