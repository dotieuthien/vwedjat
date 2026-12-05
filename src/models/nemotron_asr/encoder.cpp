// Cache-aware FastConformer encoder.
//
// Per chunk: subsampling (conv, x subsampling) -> n_layer conformer blocks
// (FF / MHSA with left-context cache / conv module with causal cache / FF).
//
// Reference: NeMo-Speech.cpp (Apache-2.0), src/asr/encoder/
//   fastconformer.cpp, rel_pos_attention.cpp, cache_aware_encoder.cpp
// Port the stock-ggml path only (skip NEMO_SPEECH_CUDA_FAST_PATHS / planar Q8),
// as plain ggml graph code; keep their SPDX header on ported code.

#include "models/nemotron_asr/nemotron_asr.hpp"

#include "core/model_loader.hpp"

#include <stdexcept>

namespace vwedjat::nemotron_asr {

int64_t Params::sub_bins() const {
    // each stride-2 conv with causal padding (2 left, 1 right) maps f bins to f / 2 + 1:
    // 128 -> 65 -> 33 -> 17 for Nemotron
    int64_t f = n_mels;
    for (uint32_t s = subsampling; s > 1; s /= 2) f = f / 2 + 1;
    return f;
}

// Tensor names are the NeMo module paths, as NeMo-Speech.cpp's converter writes them.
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
    w.pos_emb   = ml.require("encoder.pos_enc.pe", {d, 2 * int64_t(p.pos_emb_max) - 1});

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

Encoder::Encoder(const Shared & s) : s_(s) {}

void Encoder::forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) {
    (void) batch;
    (void) inputs;
    // TODO: log-mel of inputs[i].pcm (keep the STFT tail per slot), then one ggml
    // graph for the batch, reading / writing the cache of item.slot
    throw std::logic_error("nemotron-asr: Encoder::forward not implemented");
}

void Encoder::reset_slot(int slot) {
    (void) slot;
    (void) s_;
    // TODO: zero the caches of this slot
}

} // namespace vwedjat::nemotron_asr
