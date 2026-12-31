// Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Kai Hu)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// HiFi-GAN vocoder with an F0-driven source (CausalHiFTGenerator): mel -> PCM at Params::sample_rate.
//
//   mel -> F0 predictor (GPU) -> F0 per frame
//       -> harmonic source, STFT (CPU)
//   mel, source STFT -> conv_pre, 3 x (upsample, source fusion, resblocks), conv_post (GPU)
//       -> magnitude / phase -> iSTFT (CPU)
//
// Activations are {T, C} (time innermost, as PyTorch's [C, T]); mel frames are {n_mel, T}.

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::cosyvoice_3_tts_streaming {

namespace {

// Fixed by CausalHiFTGenerator and CausalConvRNNF0Predictor, not by an hparam
constexpr double  kPi = 3.14159265358979323846; // M_PI is not standard (MSVC)
constexpr int     kDilations[3]   = {1, 3, 5}; // per resblock
constexpr int64_t kConvPostKernel = 7;
constexpr int64_t kF0FirstKernel  = 4;         // looks kF0FirstKernel - 1 frames ahead
constexpr int64_t kF0Kernel       = 3;
constexpr float   kLreluSlope     = 0.1f;
constexpr float   kSineAmp        = 0.1f;      // nsf_alpha
constexpr float   kNoiseStd       = 0.003f;    // nsf_sigma
constexpr float   kVoicedF0       = 10.0f;     // nsf_voiced_threshold
constexpr float   kAudioLimit     = 0.99f;
constexpr float   kMaxMagnitude   = 100.0f;

// conv1d over x {T, IC} with w {K, IC, OC}: zero padding on the left / right, then {OC, T'}.
ggml_tensor * conv_ct(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x, int stride, int dilation,
                      int left, int right) {
    if (left || right) x = ggml_pad_ext(ctx, x, left, right, 0, 0, 0, 0, 0, 0);
    // im2col in F32: ggml_conv_1d rounds the activations to F16
    ggml_tensor * col = ggml_im2col(ctx, w, x, stride, 0, 0, 0, dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor * y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]),
                                   ggml_reshape_2d(ctx, col, col->ne[0], col->ne[1] * col->ne[2]));
    return ggml_add(ctx, y, b);
}

ggml_tensor * to_tc(ggml_context * ctx, ggml_tensor * ct) { return ggml_cont(ctx, ggml_transpose(ctx, ct)); }

ggml_tensor * conv(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x, int stride, int dilation,
                   int left, int right) {
    return to_tc(ctx, conv_ct(ctx, w, b, x, stride, dilation, left, right));
}

// causal (left-padded) conv, stride 1
ggml_tensor * causal(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x, int dilation = 1) {
    return conv(ctx, w, b, x, 1, dilation, int(w->ne[0] - 1) * dilation, 0);
}

// Snake: x + sin(alpha x)^2 / alpha, per channel
ggml_tensor * snake(ggml_context * ctx, ggml_tensor * x, ggml_tensor * alpha) {
    ggml_tensor * a = ggml_reshape_2d(ctx, alpha, 1, alpha->ne[0]);
    ggml_tensor * s = ggml_sqr(ctx, ggml_sin(ctx, ggml_mul(ctx, x, a)));
    return ggml_add(ctx, x, ggml_div(ctx, s, ggml_scale_bias(ctx, a, 1.0f, 1e-9f)));
}

ggml_tensor * resblock(ggml_context * ctx, const HiftResBlock & r, ggml_tensor * x) {
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * t = causal(ctx, r.c1w[j], r.c1b[j], snake(ctx, x, r.a1[j]), kDilations[j]);
        t = causal(ctx, r.c2w[j], r.c2b[j], snake(ctx, t, r.a2[j]));
        x = ggml_add(ctx, x, t);
    }
    return x;
}

// splitmix64 of the index: the source's uniform noise for sample n, harmonic h. The
// reference draws it once from torch's generator; any fixed uniform noise is the same model.
float source_noise(uint64_t i) {
    uint64_t z = i + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return float(z >> 40) * (1.0f / 16777216.0f);
}

std::vector<float> hann(int n) { // periodic
    std::vector<float> w(static_cast<size_t>(n), 0.0f);
    for (int k = 0; k < n; ++k) w[size_t(k)] = float(0.5 - 0.5 * std::cos(2.0 * kPi * k / n));
    return w;
}

} // namespace

HiftWeights HiftWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t C = p.hift_channels, mel = p.n_mel, src = int64_t(p.n_fft) + 2, cond = p.f0_cond_channels;
    HiftWeights w;
    auto req = [&](const std::string & name, std::vector<int64_t> shape) { return ml.require("hift." + name, shape); };
    auto resblock = [&](const std::string & pre, int64_t ch, int64_t k) {
        HiftResBlock r;
        for (int j = 0; j < 3; ++j) {
            const std::string s = std::to_string(j);
            r.c1w[j] = req(pre + "convs1." + s + ".weight", {k, ch, ch});
            r.c1b[j] = req(pre + "convs1." + s + ".bias", {ch});
            r.c2w[j] = req(pre + "convs2." + s + ".weight", {k, ch, ch});
            r.c2b[j] = req(pre + "convs2." + s + ".bias", {ch});
            r.a1[j]  = req(pre + "activations1." + s + ".alpha", {ch});
            r.a2[j]  = req(pre + "activations2." + s + ".alpha", {ch});
        }
        return r;
    };

    w.source_w = ml.read_host("hift.m_source.l_linear.weight", {int64_t(p.nb_harmonics) + 1});
    w.source_b = ml.read_host("hift.m_source.l_linear.bias", {1});
    w.conv_pre_w = req("conv_pre.weight", {int64_t(p.conv_pre_look_right) + 1, mel, C});
    w.conv_pre_b = req("conv_pre.bias", {C});

    // source downsampling: by the product of the remaining upsample rates, so each
    // fusion point gets the source at its own rate (1 at the last)
    int64_t down = 1;
    for (int i = 1; i < 3; ++i) down *= p.upsample_rates[i];
    for (int i = 0; i < 3; ++i) {
        const int64_t in = C >> i, out = C >> (i + 1);
        const std::string s = std::to_string(i);
        w.down[i]   = down;
        w.ups_w[i]  = req("ups." + s + ".weight", {p.upsample_kernel_sizes[i], in, out});
        w.ups_b[i]  = req("ups." + s + ".bias", {out});
        w.down_w[i] = req("source_downs." + s + ".weight", {down == 1 ? 1 : 2 * down, src, out});
        w.down_b[i] = req("source_downs." + s + ".bias", {out});
        w.source_res[i] = resblock("source_resblocks." + s + ".", out, p.source_kernel_sizes[i]);
        for (int r = 0; r < 3; ++r) {
            w.res[3 * i + r] = resblock("resblocks." + std::to_string(3 * i + r) + ".", out, p.resblock_kernel_sizes[r]);
        }
        if (i < 2) down /= p.upsample_rates[i + 1];
    }
    w.conv_post_w = req("conv_post.weight", {kConvPostKernel, C >> 3, src});
    w.conv_post_b = req("conv_post.bias", {src});

    for (int i = 0; i < 5; ++i) {
        const std::string s = std::to_string(2 * i); // ELUs sit between the convolutions
        w.f0_w[i] = req("f0_predictor.condnet." + s + ".weight", {i == 0 ? kF0FirstKernel : kF0Kernel, i == 0 ? mel : cond, cond});
        w.f0_b[i] = req("f0_predictor.condnet." + s + ".bias", {cond});
    }
    w.f0_cls_w = req("f0_predictor.classifier.weight", {cond});
    w.f0_cls_b = req("f0_predictor.classifier.bias", {1});
    return w;
}

HiFT::HiFT(const Shared & s, GraphRunner & gr) : s_(s), gr_(gr) {}

int64_t HiFT::samples_per_frame() const {
    const Params & p = s_.p;
    return int64_t(p.upsample_rates[0]) * p.upsample_rates[1] * p.upsample_rates[2] * p.hop_len;
}

int64_t HiFT::lookahead_frames() const {
    // F0 predictor, conv_pre, and the iSTFT's overlap with the next frame
    return (kF0FirstKernel - 1) + int64_t(s_.p.conv_pre_look_right) + 1;
}

int64_t HiFT::context_frames() const {
    const Params & p = s_.p;
    const HiftWeights & w = s_.hift;
    const double up = double(samples_per_frame());
    const double source_rate = up / p.hop_len; // source STFT frames a mel frame
    double dilations = 0;
    for (int d : kDilations) dilations += d;
    // a resblock: a dilated and a plain conv per dilation, k - 1 steps back each
    auto res = [&](uint32_t k) { return double(k - 1) * (dilations + 3); };

    // back from the PCM, a stage at a time: the stage's resblocks, then either the source
    // branch, which ends there, or the upsampling into the stage before
    double rate = up / p.hop_len, path = (kConvPostKernel - 1) / rate, longest = 0;
    for (int i = 2; i >= 0; --i) {
        uint32_t widest = 0;
        for (uint32_t k : p.resblock_kernel_sizes) widest = std::max(widest, k);
        path += res(widest) / rate;
        const int64_t d = w.down[i], down_back = d == 1 ? w.down_w[i]->ne[0] - 1 : d - 1;
        longest = std::max(longest, path + res(p.source_kernel_sizes[i]) / rate + double(down_back) / source_rate);
        path += double(p.upsample_kernel_sizes[i] - 1 + (i == 2 ? 1 : 0)) / rate; // + the reflect pad
        rate /= p.upsample_rates[i];
    }
    longest = std::max(longest, path); // conv_pre looks right only
    // the source STFT's half window, the iSTFT's overlap
    longest += double(p.n_fft / 2 + p.n_fft) / up;
    return int64_t(std::ceil(longest)) + 1;
}

std::vector<float> HiFT::f0(const std::vector<float> & mel, int64_t T, bool finalize, int64_t from) {
    const Params & p = s_.p;
    const HiftWeights & w = s_.hift;
    const int64_t look = kF0FirstKernel - 1, n_out = finalize ? T : T - look;
    if (n_out <= from) return {};
    // the causal convs after the first read (kernel - 1) frames back each
    const int64_t w0 = std::max<int64_t>(0, from - 4 * (kF0Kernel - 1)), Tw = T - w0;

    ggml_context * ctx = gr_.begin(0, 256);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.n_mel, Tw);
    ggml_set_input(m);
    ggml_tensor * x = ggml_cont(ctx, ggml_transpose(ctx, m)); // {T, n_mel}
    // the first conv looks ahead: zeros past the end, or the real frames when more come
    x = ggml_elu(ctx, conv(ctx, w.f0_w[0], w.f0_b[0], x, 1, 1, 0, finalize ? int(look) : 0));
    for (int i = 1; i < 5; ++i) x = ggml_elu(ctx, causal(ctx, w.f0_w[i], w.f0_b[i], x));
    // classifier over channels: {T, C} -> {C, T} -> {1, T}
    ggml_tensor * c = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w.f0_cls_w, w.f0_cls_w->ne[0], 1),
                                   ggml_cont(ctx, ggml_transpose(ctx, x)));
    ggml_tensor * out = ggml_abs(ctx, ggml_add(ctx, c, w.f0_cls_b));
    ggml_set_output(out);
    ggml_cgraph * gf = gr_.graph(out);
    gr_.alloc(gf);
    ggml_backend_tensor_set(m, mel.data() + w0 * p.n_mel, 0, ggml_nbytes(m));
    gr_.compute(gf);
    std::vector<float> f(static_cast<size_t>(n_out - from));
    ggml_backend_tensor_get(out, f.data(), size_t(from - w0) * sizeof(float), f.size() * sizeof(float));
    return f;
}

// SourceModuleHnNSF with SineGen2 as the causal model runs it: the phase advances once a
// frame (linear downsampling of a per-frame constant, cumulative sum, nearest upsampling),
// harmonics merged by l_linear + tanh. Then the STFT of that source.
std::vector<float> HiFT::source_stft(const std::vector<float> & f0, int64_t from) const {
    const Params & p = s_.p;
    const HiftWeights & w = s_.hift;
    const int64_t up = samples_per_frame(), T = int64_t(f0.size()), N = T * up;
    const int nh = int(p.nb_harmonics) + 1;
    const int nfft = int(p.n_fft), hop = int(p.hop_len), nb = nfft / 2 + 1, pad = nfft / 2;
    // the samples the STFT frames from mel frame `from` on read; the phase before them is added
    // up all the same
    const int64_t n0 = std::max<int64_t>(0, from * up - pad), t0 = n0 / up;

    std::vector<float> s(static_cast<size_t>(N - n0)); // s[i] is sample n0 + i
    std::vector<double> cum(static_cast<size_t>(nh), 0.0); // torch's CPU cumsum accumulates in double
    std::vector<float> sines(static_cast<size_t>(nh));
    for (int64_t t = 0; t < T; ++t) {
        for (int h = 0; h < nh; ++h) {
            const float fn  = f0[size_t(t)] * float(h + 1);
            float       rad = std::fmod(fn / float(p.sample_rate), 1.0f);
            if (rad < 0) rad += 1.0f;
            cum[size_t(h)] += double(rad);
            const float phase = float(cum[size_t(h)]) * 2.0f * float(kPi) * float(up);
            sines[size_t(h)]  = std::sin(phase) * kSineAmp;
        }
        if (t < t0) continue;
        const bool  voiced    = f0[size_t(t)] > kVoicedF0;
        const float noise_amp = voiced ? kNoiseStd : kSineAmp / 3.0f;
        for (int64_t k = 0; k < up; ++k) {
            const int64_t n = t * up + k;
            if (n < n0) continue;
            float acc = w.source_b[0];
            for (int h = 0; h < nh; ++h) {
                const float sw = (voiced ? sines[size_t(h)] : 0.0f) + noise_amp * source_noise(uint64_t(n) * uint64_t(nh) + uint64_t(h));
                acc += w.source_w[size_t(h)] * sw;
            }
            s[size_t(n - n0)] = std::tanh(acc);
        }
    }

    // torch.stft(center=True, pad_mode='reflect'), periodic Hann window
    const std::vector<float> win = hann(nfft);
    const int64_t first = from * up / hop, F = N / hop + 1 - first;
    auto at = [&](int64_t i) { // reflect padding
        if (i < 0) i = -i;
        if (i >= N) i = 2 * (N - 1) - i;
        return s[size_t(i - n0)];
    };
    std::vector<float> out(size_t(F) * size_t(2 * nb)); // {F, 2 nb}: real bins, then imaginary
    for (int64_t f = 0; f < F; ++f) {
        double frame[64];
        for (int k = 0; k < nfft; ++k) frame[k] = double(at((first + f) * hop + k - pad)) * win[size_t(k)];
        for (int b = 0; b < nb; ++b) {
            double re = 0, im = 0;
            for (int k = 0; k < nfft; ++k) {
                const double a = -2.0 * kPi * b * k / nfft;
                re += frame[k] * std::cos(a);
                im += frame[k] * std::sin(a);
            }
            out[size_t(b) * size_t(F) + size_t(f)]        = float(re);
            out[size_t(nb + b) * size_t(F) + size_t(f)]   = float(im);
        }
    }
    return out;
}

std::vector<float> HiFT::inference(const std::vector<float> & mel, int64_t T, bool finalize) {
    if (T <= (finalize ? 0 : lookahead_frames())) return {};
    return decode(mel, f0(mel, T, finalize), finalize);
}

std::vector<float> HiFT::decode(const std::vector<float> & mel, const std::vector<float> & f, bool finalize,
                                int64_t from) {
    metrics::Span span("hift");
    const Params & p = s_.p;
    const HiftWeights & w = s_.hift;
    const int64_t pre_look = p.conv_pre_look_right, up = samples_per_frame();
    const int64_t T = int64_t(f.size());                     // frames with F0: mel past it is the F0's lookahead
    if (T <= (finalize ? 0 : pre_look + 1)) return {};
    const int64_t w0 = std::max<int64_t>(0, from / up - context_frames()); // the first frame the network sees
    const int64_t Tf = T - w0;
    const std::vector<float> stft = source_stft(f, w0);
    const int64_t Fs = Tf * up / p.hop_len + 1;              // source STFT frames
    const int64_t Tx = finalize ? Tf : Tf - pre_look;        // frames conv_pre gives
    const int64_t Fx = Tx * up / p.hop_len + 1;              // source STFT frames used
    const int64_t nb = p.n_fft / 2 + 1;

    // graph nodes: ~40 per resblock
    ggml_context * ctx = gr_.begin(0, 2048);
    ggml_tensor * m  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.n_mel, Tf);
    ggml_tensor * sx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Fs, 2 * nb);
    ggml_set_input(m);
    ggml_set_input(sx);
    ggml_tensor * x = ggml_cont(ctx, ggml_transpose(ctx, m)); // {Tf, n_mel}
    x = conv(ctx, w.conv_pre_w, w.conv_pre_b, x, 1, 1, 0, finalize ? int(pre_look) : 0);
    ggml_tensor * s = Fx == Fs ? sx : ggml_view_2d(ctx, sx, Fx, 2 * nb, sx->nb[1], 0);

    for (int i = 0; i < 3; ++i) {
        x = ggml_leaky_relu(ctx, x, kLreluSlope, false);
        // nearest upsampling, then a causal conv
        const int64_t u = p.upsample_rates[i], t = x->ne[0], c = x->ne[1];
        x = ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, 1, t, c), u, t, c, 1), u * t, c);
        x = causal(ctx, w.ups_w[i], w.ups_b[i], x);
        if (i == 2) x = ggml_pad_reflect_1d(ctx, x, 1, 0);

        const int64_t d = w.down[i];
        ggml_tensor * si = d == 1 ? causal(ctx, w.down_w[i], w.down_b[i], s)
                                  : conv(ctx, w.down_w[i], w.down_b[i], s, int(d), 1, int(d - 1), 0);
        x = ggml_add(ctx, x, resblock(ctx, w.source_res[i], si));

        ggml_tensor * xs = nullptr;
        for (int r = 0; r < 3; ++r) {
            ggml_tensor * y = resblock(ctx, w.res[3 * i + r], x);
            xs = xs ? ggml_add(ctx, xs, y) : y;
        }
        x = ggml_scale(ctx, xs, 1.0f / 3.0f);
    }
    x = ggml_leaky_relu(ctx, x, 0.01f, false);
    ggml_tensor * out = conv_ct(ctx, w.conv_post_w, w.conv_post_b, x, 1, 1, int(kConvPostKernel - 1), 0); // {2 nb, Fx}
    ggml_set_output(out);
    ggml_cgraph * gf = gr_.graph(out);
    gr_.alloc(gf);
    ggml_backend_tensor_set(m, mel.data() + w0 * p.n_mel, 0, ggml_nbytes(m)); // frames w0 to T
    ggml_backend_tensor_set(sx, stft.data(), 0, ggml_nbytes(sx));
    gr_.compute(gf);
    std::vector<float> spec(static_cast<size_t>(2 * nb * Fx));
    ggml_backend_tensor_get(out, spec.data(), 0, ggml_nbytes(out));

    // torch.istft(center=True): inverse real DFT of each frame, windowed overlap-add,
    // divided by the summed squared window, n_fft / 2 trimmed from each end
    const int nfft = int(p.n_fft), hop = int(p.hop_len);
    const std::vector<float> win = hann(nfft);
    const int64_t full = int64_t(nfft) + int64_t(hop) * (Fx - 1);
    std::vector<double> y(static_cast<size_t>(full), 0.0), env(size_t(full), 0.0);
    for (int64_t f = 0; f < Fx; ++f) {
        double re[32], im[32];
        for (int64_t b = 0; b < nb; ++b) {
            const double mag   = std::min(std::exp(double(spec[size_t(f * 2 * nb + b)])), double(kMaxMagnitude));
            const double phase = std::sin(double(spec[size_t(f * 2 * nb + nb + b)]));
            re[b] = mag * std::cos(phase);
            im[b] = mag * std::sin(phase);
        }
        for (int k = 0; k < nfft; ++k) {
            double v = re[0] + re[nb - 1] * ((k & 1) ? -1.0 : 1.0); // DC and Nyquist: real parts only
            for (int64_t b = 1; b < nb - 1; ++b) {
                const double a = 2.0 * kPi * double(b) * k / nfft;
                v += 2.0 * (re[b] * std::cos(a) - im[b] * std::sin(a));
            }
            const size_t n = size_t(f * hop + k);
            y[n]   += v / nfft * win[size_t(k)];
            env[n] += double(win[size_t(k)]) * win[size_t(k)];
        }
    }
    // y[i] is sample w0 * up + i - pad of the whole PCM; the samples before `from` are only
    // the context, partly summed near y's start
    const int64_t pad = nfft / 2, n_out = full - 2 * pad - (finalize ? 0 : up), skip = from - w0 * up;
    std::vector<float> pcm(static_cast<size_t>(std::max<int64_t>(n_out - skip, 0)));
    for (int64_t n = skip; n < n_out; ++n) {
        const double v = y[size_t(n + pad)] / env[size_t(n + pad)];
        pcm[size_t(n - skip)] = float(std::clamp(v, double(-kAudioLimit), double(kAudioLimit)));
    }
    return pcm;
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
