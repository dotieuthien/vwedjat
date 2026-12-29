// HiFi-GAN vocoder with F0 source (HiFT): mel -> PCM at Params::sample_rate.

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include "core/model_loader.hpp"

#include <stdexcept>
#include <string>

namespace vwedjat::cosyvoice_3_tts_streaming {

namespace {

// Fixed by CausalHiFTGenerator and CausalConvRNNF0Predictor, not by an hparam
constexpr int     kDilations       = 3; // per resblock
constexpr int64_t kConvPostKernel  = 7;
constexpr int64_t kF0FirstKernel   = 4;
constexpr int64_t kF0Kernel        = 3;
constexpr int     kF0Convs         = 5;

} // namespace

HiftWeights HiftWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t C = p.hift_channels, mel = p.n_mel, src = int64_t(p.n_fft) + 2, cond = p.f0_cond_channels;
    HiftWeights w;
    auto req = [&](const std::string & name, std::vector<int64_t> shape) {
        w.all.push_back(ml.require("hift." + name, shape));
    };
    auto resblock = [&](const std::string & pre, int64_t ch, int64_t k) {
        for (int j = 0; j < kDilations; ++j) {
            const std::string s = std::to_string(j);
            for (const char * c : {"convs1.", "convs2."}) {
                req(pre + c + s + ".weight", {k, ch, ch});
                req(pre + c + s + ".bias", {ch});
            }
            req(pre + "activations1." + s + ".alpha", {ch});
            req(pre + "activations2." + s + ".alpha", {ch});
        }
    };

    req("m_source.l_linear.weight", {int64_t(p.nb_harmonics) + 1});
    req("m_source.l_linear.bias", {1});
    req("conv_pre.weight", {int64_t(p.conv_pre_look_right) + 1, mel, C});
    req("conv_pre.bias", {C});

    // source downsampling: by the product of the remaining upsample rates, so each
    // fusion point gets the source at its own rate (1 at the last)
    int64_t down = 1;
    for (int i = 0; i < 3; ++i) down *= i < 2 ? p.upsample_rates[i + 1] : 1;
    for (int i = 0; i < 3; ++i) {
        const int64_t in = C >> i, out = C >> (i + 1);
        const std::string s = std::to_string(i);
        req("ups." + s + ".weight", {p.upsample_kernel_sizes[i], in, out});
        req("ups." + s + ".bias", {out});
        req("source_downs." + s + ".weight", {down == 1 ? 1 : 2 * down, src, out});
        req("source_downs." + s + ".bias", {out});
        resblock("source_resblocks." + s + ".", out, p.source_kernel_sizes[i]);
        for (int r = 0; r < 3; ++r) {
            resblock("resblocks." + std::to_string(3 * i + r) + ".", out, p.resblock_kernel_sizes[r]);
        }
        if (i < 2) down /= p.upsample_rates[i + 1];
    }
    req("conv_post.weight", {kConvPostKernel, C >> 3, src});
    req("conv_post.bias", {src});

    for (int i = 0; i < kF0Convs; ++i) {
        const std::string s = std::to_string(2 * i); // ELUs sit between the convolutions
        req("f0_predictor.condnet." + s + ".weight", {i == 0 ? kF0FirstKernel : kF0Kernel, i == 0 ? mel : cond, cond});
        req("f0_predictor.condnet." + s + ".bias", {cond});
    }
    req("f0_predictor.classifier.weight", {cond});
    req("f0_predictor.classifier.bias", {1});
    return w;
}

HiFT::HiFT(const Params & p) : p_(p) {}

std::vector<float> HiFT::forward(int slot, const std::vector<float> & mel) {
    (void) slot;
    (void) mel;
    // TODO: F0 predictor, source module, upsampling convs; keep the causal tail per slot
    throw NotImplemented("cosyvoice-3-tts-streaming: HiFT::forward not implemented");
}

void HiFT::reset_slot(int slot) {
    (void) slot;
    // TODO
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
