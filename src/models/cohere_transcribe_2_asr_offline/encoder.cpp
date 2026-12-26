// SPDX-License-Identifier: Apache-2.0
//
// The encoder over whole utterances: conv subsampling (x subsampling) -> n_layer conformer
// blocks (FF/2, self-attention with rotary positions, conv module with a BatchNorm, FF/2,
// each after an RMSNorm) -> RMSNorm -> the projection the decoder attends to. A batch is
// padded to its longest utterance; the padding is zeroed where a convolution would read it
// and masked in the attention.

#include "models/cohere_transcribe_2_asr_offline/cohere_transcribe_2_asr_offline.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace vwedjat::cohere_transcribe_2_asr_offline {

int64_t Params::enc_frames(int64_t n_mel_frames) const {
    int64_t n = n_mel_frames;
    for (uint32_t s = subsampling; s > 1; s /= 2) n = halved(n);
    return n;
}

int64_t Params::sub_bins() const {
    return enc_frames(n_mels);
}

namespace {

// Both projections read the same input: one product.
FeedForward declare_ff(ModelLoader & ml, const std::string & pre, int64_t d, int64_t ff) {
    FeedForward f{};
    f.gate_up_w = ml.require_stacked(pre + "gate_up_proj.weight", {{pre + "gate_proj.weight", {d, ff}}, {pre + "up_proj.weight", {d, ff}}});
    std::vector<float>       bias = ml.read_host(pre + "gate_proj.bias", {ff});
    const std::vector<float> up   = ml.read_host(pre + "up_proj.bias", {ff});
    bias.insert(bias.end(), up.begin(), up.end());
    f.gate_up_b = ml.computed(pre + "gate_up_proj.bias", {2 * ff}, std::move(bias));
    f.down_w    = ml.require(pre + "down_proj.weight", {ff, d});
    f.down_b    = ml.require_f32(pre + "down_proj.bias", {d});
    return f;
}

} // namespace

// Tensor names are the checkpoint's (NeMo module paths). The weights of the matrix products
// stay in the file's type: bfloat16 in Cohere's checkpoints, which halves their memory and the
// time of the products, or a GGUF's Q8_0. What is added, scaled or convolved is float32, as
// those operations need.
EncoderWeights EncoderWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t d = p.n_embd, ff = p.n_ff, c = p.sub_channels, dk = d / p.n_head;
    EncoderWeights w;

    // Subsampling: conv 3x3 -> [depthwise 3x3, pointwise 1x1] x 2, each 3x3 with stride 2,
    // then a linear. The graph keeps the activations channels innermost, [c, bins, frames,
    // batch], so that a conv over one input channel and the pointwise convs are plain matrix
    // products and nothing is copied into another layout. The weights are laid out for that.
    const int64_t bins = p.sub_bins();
    auto conv = [](const char * id) { return std::string("encoder.pre_encode.conv.") + id; };
    {
        // The first conv reads a second channel that is 1 on an utterance's frames: its centre
        // tap, which always lies on the frame an output frame stands for, is the bias. A frame
        // past an utterance's end then gets no bias, and with its inputs zeroed it is zero.
        const std::vector<float> taps = ml.read_host(conv("0") + ".weight", {3, 3, 1, c});
        const std::vector<float> bias = ml.read_host(conv("0") + ".bias", {c});
        std::vector<float> both(size_t(18 * c), 0.0f);
        for (int64_t o = 0; o < c; ++o) {
            std::copy_n(taps.begin() + o * 9, 9, both.begin() + o * 18);
            both[size_t(o * 18 + 9 + 4)] = bias[size_t(o)];
        }
        w.sub_first = ml.computed(conv("0") + ".weight_and_bias", {3, 3, 2, c}, std::move(both));
    }
    const char * ids[2][2] = {{"2", "3"}, {"5", "6"}};
    for (int s = 0; s < 2; ++s) {
        const std::vector<float> taps = ml.read_host(conv(ids[s][0]) + ".weight", {3, 3, 1, c});
        const std::vector<float> dw_b = ml.read_host(conv(ids[s][0]) + ".bias", {c});
        std::vector<float> by_channel(taps.size()); // tap k of channel ch at k * c + ch
        for (int64_t ch = 0; ch < c; ++ch) {
            for (int64_t k = 0; k < 9; ++k) by_channel[size_t(k * c + ch)] = taps[size_t(ch * 9 + k)];
        }
        w.sub_dw[s] = ml.computed(conv(ids[s][0]) + ".weight_by_channel", {c, 1, 3, 3}, std::move(by_channel));
        // Nothing stands between a depthwise conv and the pointwise one after it: the first's
        // bias goes through the second's weights into its bias.
        std::vector<float>       pw   = ml.read_host(conv(ids[s][1]) + ".weight", {1, 1, c, c});
        const std::vector<float> pw_b = ml.read_host(conv(ids[s][1]) + ".bias", {c});
        std::vector<float> bias(static_cast<size_t>(c));
        for (int64_t o = 0; o < c; ++o) {
            double sum = pw_b[size_t(o)];
            for (int64_t i = 0; i < c; ++i) sum += double(pw[size_t(o * c + i)]) * double(dw_b[size_t(i)]);
            bias[size_t(o)] = float(sum);
        }
        w.sub_pw[s]   = ml.computed(conv(ids[s][1]) + ".weight_matrix", {c, c}, std::move(pw));
        w.sub_pw_b[s] = ml.computed(conv(ids[s][1]) + ".bias_with_depthwise", {c}, std::move(bias));
    }
    {
        // the linear takes each frame's channels and bins flattened with the bins innermost; the graph has the channels innermost
        const std::vector<float> lin = ml.read_host("encoder.pre_encode.out.weight", {c * bins, d});
        std::vector<float> by_bin(lin.size());
        for (int64_t o = 0; o < d; ++o) {
            for (int64_t ch = 0; ch < c; ++ch) {
                for (int64_t b = 0; b < bins; ++b) by_bin[size_t(o * c * bins + b * c + ch)] = lin[size_t(o * c * bins + ch * bins + b)];
            }
        }
        w.sub_out_w = ml.computed("encoder.pre_encode.out.weight_by_bin", {c * bins, d}, std::move(by_bin));
    }
    w.sub_out_b = ml.require_f32("encoder.pre_encode.out.bias", {d});

    for (uint32_t i = 0; i < p.n_layer; ++i) {
        const std::string pre = "encoder.layers." + std::to_string(i) + ".";
        auto req = [&](const char * name, std::vector<int64_t> shape) { return ml.require_f32(pre + name, shape); };
        ConformerLayer L{};
        L.ff1_norm  = req("norm_feed_forward1.weight", {d});
        L.ff1       = declare_ff(ml, pre + "feed_forward1.", d, ff);
        L.att_norm  = req("norm_self_att.weight", {d});
        // the query, key and value projections read the same input: one product
        L.qkv       = ml.require_stacked(pre + "self_attn.linear_qkv.weight", {{pre + "self_attn.linear_q.weight", {d, d}},
                                                                               {pre + "self_attn.linear_k.weight", {d, d}},
                                                                               {pre + "self_attn.linear_v.weight", {d, d}}});
        L.out       = ml.require(pre + "self_attn.linear_out.weight", {d, d});
        L.out_b     = req("self_attn.linear_out.bias", {d});
        {
            const int64_t            H = p.n_head;
            const std::vector<float> q = ml.read_host(pre + "self_attn.q_norm.weight", {dk}), k = ml.read_host(pre + "self_attn.k_norm.weight", {dk});
            std::vector<float> both;
            for (int64_t h = 0; h < 2 * H; ++h) both.insert(both.end(), (h < H ? q : k).begin(), (h < H ? q : k).end());
            L.qk_norm = ml.computed(pre + "self_attn.qk_norm.weight", {dk, 2 * H}, std::move(both));
        }
        L.conv_norm = req("norm_conv.weight", {d});
        L.pw1       = ml.require(pre + "conv.pointwise_conv1.weight", {d, 2 * d});
        L.pw1_b     = req("conv.pointwise_conv1.bias", {2 * d});
        // The depthwise conv's bias and the BatchNorm of inference are a scale and a shift per
        // channel: (x + conv_bias - mean) / sqrt(var + eps) * weight + bias, eps as
        // torch.nn.BatchNorm1d's default. The scale goes into the conv's taps.
        const int64_t K = p.conv_kernel;
        {
            const std::string bn = pre + "conv.batch_norm.";
            const std::vector<float> conv_bias = ml.read_host(pre + "conv.depthwise_conv.bias", {d});
            const std::vector<float> weight = ml.read_host(bn + "weight", {d}), bias = ml.read_host(bn + "bias", {d});
            const std::vector<float> mean = ml.read_host(bn + "running_mean", {d}), var = ml.read_host(bn + "running_var", {d});
            std::vector<float> scale(static_cast<size_t>(d)), shift(static_cast<size_t>(d));
            for (size_t j = 0; j < size_t(d); ++j) {
                scale[j] = weight[j] / std::sqrt(var[j] + 1e-5f);
                shift[j] = bias[j] + (conv_bias[j] - mean[j]) * scale[j];
            }
            // The conv reads frames of n_embd channels as they lie in the activations (channels
            // innermost), which takes a kernel laid out the same way: tap k of channel c at
            // k * n_embd + c.
            const std::vector<float> taps = ml.read_host(pre + "conv.depthwise_conv.weight", {K, 1, d});
            std::vector<float> by_channel(taps.size());
            for (int64_t ch = 0; ch < d; ++ch) {
                for (int64_t k = 0; k < K; ++k) by_channel[size_t(k * d + ch)] = taps[size_t(ch * K + k)] * scale[size_t(ch)];
            }
            L.dw       = ml.computed(pre + "conv.depthwise_conv.weight_by_channel", {d, 1, K, 1}, std::move(by_channel));
            L.bn_shift = ml.computed(bn + "shift", {d}, std::move(shift));
            ml.ignore_prefix(bn + "num_batches_tracked"); // a training counter
        }
        L.pw2       = ml.require(pre + "conv.pointwise_conv2.weight", {d, d});
        L.pw2_b     = req("conv.pointwise_conv2.bias", {d});
        L.ff2_norm  = req("norm_feed_forward2.weight", {d});
        L.ff2       = declare_ff(ml, pre + "feed_forward2.", d, ff);
        w.layers.push_back(L);
    }
    w.final_norm = ml.require_f32("encoder.final_norm.weight", {d});
    w.bridge     = ml.require("transf_decoder._decoder.encoder_bridge.weight", {d, p.dec_embd});
    return w;
}

namespace {

// t *= factor, in the tensor's own type, on its device
void scale_in_place(ggml_tensor * t, float factor) {
    const size_t n = size_t(ggml_nelements(t));
    std::vector<float> x(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, x.data(), 0, ggml_nbytes(t));
        for (float & v : x) v *= factor;
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> raw(n);
        ggml_backend_tensor_get(t, raw.data(), 0, ggml_nbytes(t));
        ggml_bf16_to_fp32_row(raw.data(), x.data(), int64_t(n));
        for (float & v : x) v *= factor;
        ggml_fp32_to_bf16_row_ref(x.data(), raw.data(), int64_t(n));
        ggml_backend_tensor_set(t, raw.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_Q8_0) {
        // a block is its step, a float16, and 32 multiples of it
        const size_t      block = ggml_type_size(t->type);
        std::vector<char> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        for (size_t at = 0; at < raw.size(); at += block) {
            ggml_fp16_t step;
            std::memcpy(&step, raw.data() + at, sizeof(step));
            step = ggml_fp32_to_fp16(ggml_fp16_to_fp32(step) * factor);
            std::memcpy(raw.data() + at, &step, sizeof(step));
        }
        ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
    } else {
        throw std::logic_error(std::string("cohere-transcribe-2-asr-offline: cannot scale a ") + ggml_type_name(t->type) + " tensor");
    }
}

} // namespace

// A conformer block adds half of each feed-forward's output. Half is a power of two, so
// halving the last projection's weights and bias gives the same sums, exactly, in any float
// type, and the graph has no scaling left. The step of a Q8_0 block of very small weights is a
// subnormal float16 and may round, by less than the quantization did.
void EncoderWeights::fold_half_steps() {
    for (ConformerLayer & L : layers) {
        for (FeedForward * f : {&L.ff1, &L.ff2}) {
            scale_in_place(f->down_w, 0.5f);
            scale_in_place(f->down_b, 0.5f);
        }
    }
}

namespace {

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    return b ? ggml_add(ctx, y, b) : y;
}

ggml_tensor * feed_forward(ggml_context * ctx, const FeedForward & f, ggml_tensor * x) {
    return linear(ctx, f.down_w, f.down_b, ggml_swiglu(ctx, linear(ctx, f.gate_up_w, f.gate_up_b, x)));
}

} // namespace

Encoder::Encoder(const Shared & s, GraphRunner & gr) : s_(s), gr_(gr) {}

void Encoder::forward(const std::vector<const std::vector<float> *> & mel, std::vector<std::vector<float>> & out) {
    metrics::Span span("encoder");
    const Params & p = s_.p;
    const EncoderWeights & w = s_.enc;
    const int64_t d = p.n_embd, H = p.n_head, dk = d / H, K = p.conv_kernel, B = int64_t(mel.size());
    if (B < 1) throw std::logic_error("cohere-transcribe-2-asr-offline: encoder batch of 0 utterances");

    // frames of each utterance: mel, after each of the first two stride-2 stages, encoder
    std::vector<int64_t> n_mel(static_cast<size_t>(B)), n1(static_cast<size_t>(B)), n2(static_cast<size_t>(B)),
        n_enc(static_cast<size_t>(B));
    int64_t Tm = 0;
    for (int64_t b = 0; b < B; ++b) {
        const size_t size = mel[size_t(b)]->size();
        if (size == 0 || size % p.n_mels != 0) {
            throw std::logic_error("cohere-transcribe-2-asr-offline: " + std::to_string(size) + " mel floats, not frames of " +
                                   std::to_string(p.n_mels));
        }
        n_mel[size_t(b)] = int64_t(size / p.n_mels);
        n1[size_t(b)]    = Params::halved(n_mel[size_t(b)]);
        n2[size_t(b)]    = Params::halved(n1[size_t(b)]);
        n_enc[size_t(b)] = p.enc_frames(n_mel[size_t(b)]);
        Tm = std::max(Tm, n_mel[size_t(b)]);
    }
    if (Tm > int64_t(p.max_mel_frames)) {
        throw std::runtime_error("cohere-transcribe-2-asr-offline: an utterance of " + std::to_string(Tm) +
                                 " mel frames, the model takes " + std::to_string(p.max_mel_frames));
    }
    const int64_t T1 = Params::halved(Tm), T2 = Params::halved(T1), T = p.enc_frames(Tm);
    bool padded = false;
    for (int64_t b = 0; b < B; ++b) padded = padded || n_mel[size_t(b)] != Tm;

    // room for every tensor of the graph: ggml aborts past the limit
    ggml_context * ctx = gr_.begin(0, 512 + 256 * size_t(p.n_layer));

    // (bins, frames, 2, batch): the log-mel, and 1 on the frames of an utterance (0 past its end)
    ggml_tensor * mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, p.n_mels, Tm, 2, B);
    ggml_set_input(mel_in);
    // each frame's position, for the rotary angles
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_set_input(pos);
    // With utterances of several lengths, three kinds of mask (1 on an utterance's frames, 0
    // past its end; the attention's is 0 and -infinity, in half precision as that op reads it):
    //   - in each of the first two stride-2 stages, so that the next one reads zeros past
    //     the end of an utterance, as it does when the utterance is alone
    //   - on the keys of the attention
    //   - before the depthwise conv of each conformer block
    ggml_tensor * sub_mask[2] = {nullptr, nullptr}, * key_mask = nullptr, * frame_mask = nullptr;
    if (padded) {
        sub_mask[0] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, T1, B);
        sub_mask[1] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, T2, B);
        key_mask    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, T, T, 1, B);
        frame_mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T * B);
        for (ggml_tensor * t : {sub_mask[0], sub_mask[1], key_mask, frame_mask}) ggml_set_input(t);
    }
    auto masked = [&](ggml_tensor * t, ggml_tensor * mask) { return mask ? ggml_mul(ctx, t, mask) : t; };

    // Subsampling, the activations [c, bins, frames, batch]. The first conv as a product
    // over the patches each output position reads, 18 floats to c: the mask goes on the
    // patches, which zeroes a frame past an utterance's end, its bias included (see sub_first).
    const int64_t c = p.sub_channels;
    ggml_tensor * x = ggml_im2col(ctx, w.sub_first, mel_in, 2, 2, 1, 1, 1, 1, true, GGML_TYPE_F32); // [18, bins / 2, T1, B]
    x = ggml_silu(ctx, ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w.sub_first, 18, c),
                                    ggml_reshape_2d(ctx, masked(x, sub_mask[0]), 18, x->ne[1] * x->ne[2] * B)));
    x = ggml_reshape_4d(ctx, x, c, Params::halved(p.n_mels), T1, B);
    for (int s = 0; s < 2; ++s) {
        // The depthwise conv takes the activations as they lie when it is handed that layout
        // as a permuted view (and its taps likewise), and returns its result the same way.
        ggml_tensor * dw = ggml_conv_2d_dw_direct(ctx, ggml_permute(ctx, w.sub_dw[s], 3, 2, 0, 1), ggml_permute(ctx, x, 2, 0, 1, 3),
                                                  2, 2, 1, 1, 1, 1);
        const int64_t ne[3] = {dw->ne[0], dw->ne[1], dw->ne[3]}; // bins, frames, batch
        dw = ggml_reshape_2d(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3), c, ne[0] * ne[1] * ne[2]);
        x  = ggml_silu(ctx, linear(ctx, w.sub_pw[s], w.sub_pw_b[s], dw));
        x  = ggml_reshape_4d(ctx, x, c, ne[0], ne[1], ne[2]);
        if (s == 0) x = masked(x, sub_mask[1]);
    }
    if (x->ne[2] != T || x->ne[1] != p.sub_bins()) {
        throw std::logic_error("cohere-transcribe-2-asr-offline: subsampling gave " + std::to_string(x->ne[2]) + " frames of " +
                               std::to_string(x->ne[1]) + " bins, expected " + std::to_string(T) + " of " + std::to_string(p.sub_bins()));
    }
    x = linear(ctx, w.sub_out_w, w.sub_out_b, ggml_reshape_2d(ctx, x, c * x->ne[1], T * B));

    // B is the batch. Activations are [d, T * B]: the frames of utterance b are columns b * T .. b * T + T - 1.
    const float scale = 1.0f / std::sqrt(float(dk));
    // [dk, H, T, B] as the attention reads it: a head's frames side by side, [dk, T, H, B]
    auto by_head = [&](ggml_tensor * t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        const ConformerLayer & Lw = w.layers[l];

        // FF1 (the half step is in its weights)
        ggml_tensor * res = ggml_add(ctx, x, feed_forward(ctx, Lw.ff1, rms_norm(ctx, x, Lw.ff1_norm, p.rms_eps)));

        // self-attention, every frame of an utterance over all its frames
        {
            ggml_tensor * xn = rms_norm(ctx, res, Lw.att_norm, p.rms_eps);
            ggml_tensor * qkv = ggml_mul_mat(ctx, Lw.qkv, xn); // [3 * d, T * B]: a frame's queries, keys and values
            const size_t  head = size_t(dk) * sizeof(float), frame = qkv->nb[1];
            // the queries and the keys, 2 * H heads a frame: normalized per head and turned by their frame's angles
            ggml_tensor * qk = ggml_view_3d(ctx, qkv, dk, 2 * H, T * B, head, frame, 0);
            qk = ggml_mul(ctx, ggml_rms_norm(ctx, qk, p.rms_eps), Lw.qk_norm);
            qk = ggml_rope_ext(ctx, ggml_reshape_4d(ctx, qk, dk, 2 * H, T, B), pos, nullptr, int(dk), GGML_ROPE_TYPE_NEOX, 0, p.rope_theta,
                               1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor * q = by_head(ggml_view_4d(ctx, qk, dk, H, T, B, qk->nb[1], qk->nb[2], qk->nb[3], 0));
            // the attention takes keys and values in half precision: the copy that lays them out by head makes them so
            ggml_tensor * k = ggml_cast(ctx, by_head(ggml_view_4d(ctx, qk, dk, H, T, B, qk->nb[1], qk->nb[2], qk->nb[3], size_t(H) * head)),
                                        GGML_TYPE_F16);
            ggml_tensor * v = ggml_cast(ctx, by_head(ggml_view_4d(ctx, qkv, dk, H, T, B, head, frame, size_t(T) * frame, size_t(2 * H) * head)),
                                        GGML_TYPE_F16);
            ggml_tensor * heads = ggml_flash_attn_ext(ctx, q, k, v, key_mask, scale, 0.0f, 0.0f); // [dk, H, T, B]
            res = ggml_add(ctx, res, linear(ctx, Lw.out, Lw.out_b, ggml_reshape_2d(ctx, heads, d, T * B)));
        }

        // conv module: pointwise + GLU, depthwise over the utterance (zeros around it), BatchNorm, SiLU, pointwise
        {
            ggml_tensor * xn = rms_norm(ctx, res, Lw.conv_norm, p.rms_eps);
            // The two halves of the pointwise conv as a product each, with the rows of the
            // weight they take: the same work as one product, and no half is cut out of a result.
            const size_t row = Lw.pw1->nb[1], fl = sizeof(float);
            ggml_tensor * a  = ggml_add(ctx, ggml_mul_mat(ctx, ggml_view_2d(ctx, Lw.pw1, d, d, row, 0), xn),
                                        ggml_view_1d(ctx, Lw.pw1_b, d, 0));
            ggml_tensor * g  = ggml_add(ctx, ggml_mul_mat(ctx, ggml_view_2d(ctx, Lw.pw1, d, d, row, size_t(d) * row), xn),
                                        ggml_view_1d(ctx, Lw.pw1_b, d, size_t(d) * fl));
            ggml_tensor * glu = masked(ggml_mul(ctx, a, ggml_sigmoid(ctx, g)), frame_mask);           // [d, T * B]

            // As a 2-D depthwise conv of height 1: that op is one node with a batch axis. It
            // takes the frames as they lie, channels innermost, when it is handed that layout as
            // a permuted view (and the kernel likewise), and returns its result the same way.
            ggml_tensor * frames = ggml_permute(ctx, ggml_reshape_4d(ctx, glu, d, T, 1, B), 2, 0, 1, 3); // [T, 1, d, B]
            ggml_tensor * dw = ggml_conv_2d_dw_direct(ctx, ggml_permute(ctx, Lw.dw, 3, 2, 0, 1), frames, 1, 1, int((K - 1) / 2), 0, 1, 1);
            dw = ggml_reshape_2d(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3), d, T * B);                   // [d, T * B]
            dw = ggml_silu(ctx, ggml_add(ctx, dw, Lw.bn_shift));
            res = ggml_add(ctx, res, linear(ctx, Lw.pw2, Lw.pw2_b, dw));
        }

        // FF2 (half step likewise)
        x = ggml_add(ctx, res, feed_forward(ctx, Lw.ff2, rms_norm(ctx, res, Lw.ff2_norm, p.rms_eps)));
    }

    ggml_tensor * proj = ggml_mul_mat(ctx, w.bridge, rms_norm(ctx, x, w.final_norm, p.rms_eps)); // [dec_embd, T * B]
    ggml_set_output(proj);
    ggml_cgraph * gf = gr_.graph(proj);
    gr_.alloc(gf);

    {
        const size_t plane = size_t(p.n_mels) * size_t(Tm);
        std::vector<float> m(plane * 2 * size_t(B), 0.0f); // zeros past the end of an utterance
        for (int64_t b = 0; b < B; ++b) {
            std::copy(mel[size_t(b)]->begin(), mel[size_t(b)]->end(), m.begin() + std::ptrdiff_t(plane * 2 * size_t(b)));
            std::fill_n(m.begin() + std::ptrdiff_t(plane * (2 * size_t(b) + 1)), mel[size_t(b)]->size(), 1.0f);
        }
        ggml_backend_tensor_set(mel_in, m.data(), 0, ggml_nbytes(mel_in));
        std::vector<int32_t> frame(static_cast<size_t>(T));
        for (int64_t t = 0; t < T; ++t) frame[size_t(t)] = int32_t(t);
        ggml_backend_tensor_set(pos, frame.data(), 0, ggml_nbytes(pos));
    }
    if (padded) {
        std::vector<float> m1(size_t(T1 * B), 0.0f), m2(size_t(T2 * B), 0.0f), frames(size_t(T * B), 0.0f);
        std::vector<ggml_fp16_t> keys(size_t(T * T * B), ggml_fp32_to_fp16(0.0f));
        for (int64_t b = 0; b < B; ++b) {
            std::fill_n(m1.begin() + b * T1, n1[size_t(b)], 1.0f);
            std::fill_n(m2.begin() + b * T2, n2[size_t(b)], 1.0f);
            std::fill_n(frames.begin() + b * T, n_enc[size_t(b)], 1.0f);
            for (int64_t i = 0; i < T; ++i) { // frame i, its keys from the utterance's end on
                std::fill(keys.begin() + (b * T + i) * T + n_enc[size_t(b)], keys.begin() + (b * T + i + 1) * T, ggml_fp32_to_fp16(-INFINITY));
            }
        }
        ggml_backend_tensor_set(sub_mask[0], m1.data(), 0, ggml_nbytes(sub_mask[0]));
        ggml_backend_tensor_set(sub_mask[1], m2.data(), 0, ggml_nbytes(sub_mask[1]));
        ggml_backend_tensor_set(frame_mask, frames.data(), 0, ggml_nbytes(frame_mask));
        ggml_backend_tensor_set(key_mask, keys.data(), 0, ggml_nbytes(key_mask));
    }
    gr_.compute(gf);

    const size_t D = p.dec_embd;
    std::vector<float> all(D * size_t(T * B));
    ggml_backend_tensor_get(proj, all.data(), 0, ggml_nbytes(proj));
    out.resize(size_t(B));
    for (int64_t b = 0; b < B; ++b) {
        const auto from = all.begin() + std::ptrdiff_t(D * size_t(b * T));
        out[size_t(b)].assign(from, from + std::ptrdiff_t(D * size_t(n_enc[size_t(b)])));
    }
}

} // namespace vwedjat::cohere_transcribe_2_asr_offline
