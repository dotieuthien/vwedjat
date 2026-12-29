// Flow matching: speech tokens -> mel frames (DiT estimator, ODE solver steps).

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include "core/model_loader.hpp"

#include <stdexcept>
#include <string>

namespace vwedjat::cosyvoice_3_tts_streaming {

namespace {

// Fixed by the DiT (F5-TTS blocks), not by an hparam
constexpr int64_t kTimeFreqDim   = 256; // sinusoidal timestep embedding
constexpr int64_t kConvPosKernel = 31;  // conv_pos_embed
constexpr int64_t kConvPosGroups = 16;
constexpr int64_t kLookaheadConv2Kernel = 3;

} // namespace

FlowWeights FlowWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t mel = p.n_mel, dim = p.dit_dim, inner = int64_t(p.dit_n_head) * p.dit_head_dim;
    const int64_t ff = dim * p.dit_ff_mult, la = p.pre_lookahead_channels;
    FlowWeights w;
    auto req = [&](const std::string & name, std::vector<int64_t> shape) {
        w.all.push_back(ml.require("flow." + name, shape));
    };
    req("input_embedding.weight", {mel, p.speech_vocab_size});
    req("pre_lookahead_layer.conv1.weight", {p.pre_lookahead_len + 1, mel, la});
    req("pre_lookahead_layer.conv1.bias", {la});
    req("pre_lookahead_layer.conv2.weight", {kLookaheadConv2Kernel, la, mel});
    req("pre_lookahead_layer.conv2.bias", {mel});
    req("spk_embed_affine_layer.weight", {p.spk_embed_dim, mel});
    req("spk_embed_affine_layer.bias", {mel});

    const std::string e = "dit.";
    req(e + "time_embed.time_mlp.0.weight", {kTimeFreqDim, dim});
    req(e + "time_embed.time_mlp.0.bias", {dim});
    req(e + "time_embed.time_mlp.2.weight", {dim, dim});
    req(e + "time_embed.time_mlp.2.bias", {dim});
    req(e + "input_embed.proj.weight", {4 * mel, dim}); // [x, cond, mu, spk]
    req(e + "input_embed.proj.bias", {dim});
    for (const char * c : {"conv1", "conv2"}) {
        req(e + "input_embed.conv_pos_embed." + c + ".0.weight", {kConvPosKernel, dim / kConvPosGroups, dim});
        req(e + "input_embed.conv_pos_embed." + c + ".0.bias", {dim});
    }
    for (uint32_t i = 0; i < p.dit_depth; ++i) {
        const std::string b = e + "transformer_blocks." + std::to_string(i) + ".";
        req(b + "attn_norm.linear.weight", {dim, 6 * dim});
        req(b + "attn_norm.linear.bias", {6 * dim});
        for (const char * x : {"to_q", "to_k", "to_v"}) {
            req(b + "attn." + x + ".weight", {dim, inner});
            req(b + "attn." + x + ".bias", {inner});
        }
        req(b + "attn.to_out.0.weight", {inner, dim});
        req(b + "attn.to_out.0.bias", {dim});
        req(b + "ff.ff.0.0.weight", {dim, ff});
        req(b + "ff.ff.0.0.bias", {ff});
        req(b + "ff.ff.2.weight", {ff, dim});
        req(b + "ff.ff.2.bias", {dim});
    }
    req(e + "norm_out.linear.weight", {dim, 2 * dim});
    req(e + "norm_out.linear.bias", {2 * dim});
    req(e + "proj_out.weight", {dim, mel});
    req(e + "proj_out.bias", {mel});
    return w;
}

Flow::Flow(const Params & p) : p_(p) {}

std::vector<float> Flow::forward(int slot, const std::vector<int32_t> & tokens) {
    (void) slot;
    (void) tokens;
    // TODO: token embedding + upsampling, estimator over N solver steps, keep the causal tail per slot
    throw NotImplemented("cosyvoice-3-tts-streaming: Flow::forward not implemented");
}

void Flow::reset_slot(int slot) {
    (void) slot;
    // TODO
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
