// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Log-mel features as the model's feature extractor computes them: dither, pre-emphasis, centered
// STFT with a Hann window, Slaney mel filters, log, then zero mean and unit variance per mel bin
// over the utterance. The dither is drawn on the CPU, the rest is the head of the encoder's graph.
//
// The dither is noise of 1e-5 whose generator is seeded with the number of samples, so an
// utterance always gets the same: it is part of the features, and it is what stands in for a
// signal in digital silence. dither() draws what torch.randn does on a CPU.

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include "core/cpu.hpp"
#include "layers/mel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <thread>

namespace vwedjat::cohere_transcribe_2 {

namespace {

constexpr double kPi          = 3.14159265358979323846;
constexpr float  kLogGuard    = 1.0f / (1 << 24);
constexpr float  kStdGuard    = 1e-5f;
constexpr size_t kNormalBlock = 16; // torch turns 16 uniform values at a time into normal ones
constexpr int    kThreads     = 8;  // that prepare the samples of a batch, at most

// log(x), x in (0, 1], and the cosine and sine of 2 pi t, t in [0, 1), to a few units in the
// last place of a float. Without branches or calls, so that a loop over them is vectorized: the
// C library's took most of the time of the features.
float fast_log(float x) {
    int32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const int32_t e = (bits - 0x3f3504f3) >> 23; // x = m 2^e, m in [sqrt(1/2), sqrt(2))
    bits -= e * (1 << 23);
    float m;
    std::memcpy(&m, &bits, sizeof m);
    const float f = m - 1.0f, z = f * f;
    float y = 7.0376836292e-2f; // Cephes logf
    y = y * f - 1.1514610310e-1f;
    y = y * f + 1.1676998740e-1f;
    y = y * f - 1.2420140846e-1f;
    y = y * f + 1.4249322787e-1f;
    y = y * f - 1.6668057665e-1f;
    y = y * f + 2.0000714765e-1f;
    y = y * f - 2.4999993993e-1f;
    y = y * f + 3.3333331174e-1f;
    return f + (y * f * z - 0.5f * z) + float(e) * 0.69314718056f;
}

void fast_cos_sin(float t, float & c, float & s) {
    const int32_t q = int32_t(t * 4.0f + 0.5f); // the nearest quarter turn, and the rest in radians
    const float   r = (t - float(q) * 0.25f) * float(2.0 * kPi), z = r * r;
    const float   sr = r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f - z * 1.9515295891e-4f)); // Cephes sinf, cosf
    const float   cr = 1.0f - 0.5f * z + z * z * (4.166664568298827e-2f + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f));
    const float   u = (q & 1) ? sr : cr, v = (q & 1) ? cr : sr;
    c = ((q + 1) & 2) ? -u : u;
    s = (q & 2) ? -v : v;
}

// torch.randn(n) of a CPU generator seeded with n, n >= 16
std::vector<float> dither(size_t n) {
    std::mt19937 gen{uint32_t(n)};
    const auto uniform = [&] { return float(gen() & 0xFFFFFFu) * (1.0f / (1 << 24)); };
    const auto to_normal = [](float * x) { // Box-Muller, 8 pairs
        constexpr size_t half = kNormalBlock / 2;
        float re[half], im[half];
        for (size_t j = 0; j < half; ++j) {
            const float radius = std::sqrt(-2.0f * fast_log(1.0f - x[j]));
            float c, s;
            fast_cos_sin(x[j + half], c, s);
            re[j] = radius * c;
            im[j] = radius * s;
        }
        std::copy_n(re, half, x);
        std::copy_n(im, half, x + half);
    };
    std::vector<float> x(n);
    for (float & v : x) v = uniform();
    for (size_t i = 0; i + kNormalBlock <= n; i += kNormalBlock) to_normal(x.data() + i);
    if (n % kNormalBlock != 0) { // the last block again, from new values
        float * last = x.data() + n - kNormalBlock;
        for (size_t j = 0; j < kNormalBlock; ++j) last[j] = uniform();
        to_normal(last);
    }
    return x;
}

// Up to n samples of pcm with the dither, after pre-emphasis.
void prepare(const Params & p, const std::vector<float> & pcm, float * out, int64_t n) {
    std::vector<float> x = pcm;
    if (p.dither > 0.0f) {
        const std::vector<float> noise = dither(pcm.size());
        for (size_t i = 0; i < x.size(); ++i) x[i] += p.dither * noise[i];
    }
    out[0] = x[0];
    for (int64_t i = 1; i < std::min(n, int64_t(x.size())); ++i) out[i] = x[size_t(i)] - p.preemph * x[size_t(i - 1)];
}

// work(i) for every i below n, on a few threads. Rethrows the first exception, by i.
template <typename F> void parallel_for(size_t n, const F & work) {
    std::vector<std::exception_ptr> errors(n);
    std::atomic<size_t>             next{0};
    const auto run = [&] {
        for (size_t i = next++; i < n; i = next++) {
            try {
                work(i);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
    };
    std::vector<std::thread> threads;
    for (size_t i = 1; i < std::min(n, size_t(std::min(kThreads, effective_cpu_count()))); ++i) threads.emplace_back(run);
    run();
    for (std::thread & t : threads) t.join();
    for (const std::exception_ptr & e : errors) {
        if (e) std::rethrow_exception(e);
    }
}

// A frame's spectrum spans many orders of magnitude, but CUDA multiplies F32 matrices with 10
// bits of mantissa (TF32), which alone puts log-mel values off by up to 0.6. Both operands are
// split into three bfloat16 pieces, each exact there, and the six products that matter are
// summed by one product: [w1; w1; w2; w2; w3; w1] times [x1; x2; x1; x2; x1; x3].

float round_bf16(float x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); }

// w [M][K] (ggml [K, M]) -> [M][6 K]
std::vector<float> split_weights(const std::vector<float> & w, int64_t K, int64_t M) {
    std::vector<float> out(size_t(6 * K * M));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            const float v = w[size_t(m * K + k)], v1 = round_bf16(v), v2 = round_bf16(v - v1), v3 = v - v1 - v2;
            const float pieces[6] = {v1, v1, v2, v2, v3, v1};
            for (int64_t j = 0; j < 6; ++j) out[size_t(m * 6 * K + j * K + k)] = pieces[j];
        }
    }
    return out;
}

// w6 [6 K, M] from split_weights, x [K, N] -> [M, N]
ggml_tensor * split_mul_mat(ggml_context * ctx, ggml_tensor * w6, ggml_tensor * x) {
    const auto rounded = [&](ggml_tensor * t) { return ggml_cast(ctx, ggml_cast(ctx, t, GGML_TYPE_BF16), GGML_TYPE_F32); };
    ggml_tensor * x1 = rounded(x), * rest = ggml_sub(ctx, x, x1), * x2 = rounded(rest), * x3 = ggml_sub(ctx, rest, x2);
    ggml_tensor * x12 = ggml_concat(ctx, x1, x2, 0);
    ggml_tensor * x6  = ggml_concat(ctx, ggml_concat(ctx, x12, x12, 0), ggml_concat(ctx, x1, x3, 0), 0);
    ggml_tensor * out = ggml_mul_mat(ctx, w6, x6);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

} // namespace

FbankWeights FbankWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t n = p.n_fft, len = p.win_length, bins = n / 2 + 1, first = (n - len) / 2;
    if (n < 2 || n % 2 != 0 || len < 2 || len > n || p.hop_length == 0 || p.n_mels == 0) {
        throw std::runtime_error("cohere-transcribe-2: features with n_fft " + std::to_string(n) + ", win_length " +
                                 std::to_string(len) + ", hop_length " + std::to_string(p.hop_length) + ", " +
                                 std::to_string(p.n_mels) + " mel bins: n_fft must be even, no shorter than the "
                                 "window, and none may be 0");
    }
    // the window lies in the middle of the n_fft samples of a frame: only its samples count
    std::vector<float> dft(size_t(2 * bins * len));
    for (int64_t k = 0; k < bins; ++k) {
        for (int64_t i = 0; i < len; ++i) {
            const double window = float(0.5 * (1.0 - std::cos(2.0 * kPi * double(i) / double(len - 1))));
            const double angle  = -2.0 * kPi * double((k * (i + first)) % n) / double(n);
            dft[size_t(2 * k * len + i)]       = float(window * std::cos(angle));
            dft[size_t((2 * k + 1) * len + i)] = float(window * std::sin(angle));
        }
    }
    const std::vector<float> mel = layers::mel_filter_bank(bins, p.n_mels, 0.0, p.sample_rate / 2.0, p.sample_rate, layers::MelNorm::Slaney,
                                                           layers::MelScale::Slaney);
    FbankWeights w;
    w.dft = ml.computed("fbank.dft", {6 * len, 2 * bins}, split_weights(dft, len, 2 * bins));
    w.mel = ml.computed("fbank.mel", {6 * bins, p.n_mels}, split_weights(mel, bins, p.n_mels));
    return w;
}

ggml_tensor * log_mel(ggml_context * ctx, const Params & p, const FbankWeights & w, GraphInputs & in,
                      const std::vector<const std::vector<float> *> & pcm, const std::vector<int64_t> & n_frames) {
    const int64_t B = int64_t(pcm.size()), N = *std::max_element(n_frames.begin(), n_frames.end());
    const int64_t M = p.n_mels, len = p.win_length, hop = p.hop_length, bins = p.n_fft / 2 + 1;
    // frame t is the window around sample t * hop_length, with zeros before the first sample
    const int64_t lead = len / 2, S = (N - 1) * hop + len;
    std::vector<float> samples(size_t(S * B), 0.0f), valid(size_t(N * B), 0.0f), per_n, per_n1;
    parallel_for(pcm.size(), [&](size_t b) { prepare(p, *pcm[b], samples.data() + int64_t(b) * S + lead, S - lead); });
    for (int64_t b = 0; b < B; ++b) {
        std::fill_n(valid.begin() + b * N, n_frames[size_t(b)], 1.0f);
        per_n.push_back(1.0f / float(n_frames[size_t(b)]));
        per_n1.push_back(1.0f / float(n_frames[size_t(b)] - 1));
    }
    ggml_tensor * x    = in.add(ctx, {S, B}, std::move(samples));
    ggml_tensor * mask = in.add(ctx, {1, N, B}, std::move(valid));
    ggml_tensor * n    = in.add(ctx, {1, 1, B}, std::move(per_n)), * n1 = in.add(ctx, {1, 1, B}, std::move(per_n1));

    x = ggml_cont(ctx, ggml_view_3d(ctx, x, len, N, B, size_t(hop) * x->nb[0], x->nb[1], 0)); // overlapping frames
    x = split_mul_mat(ctx, w.dft, ggml_reshape_2d(ctx, x, len, N * B));                       // [2 bins, N B]: (re, im) per bin
    x = ggml_sum_rows(ctx, ggml_reshape_3d(ctx, ggml_sqr(ctx, x), 2, bins, N * B));
    x = split_mul_mat(ctx, w.mel, ggml_reshape_2d(ctx, x, bins, N * B));
    x = ggml_log(ctx, ggml_scale_bias(ctx, x, 1.0f, kLogGuard));
    x = ggml_mul(ctx, ggml_reshape_3d(ctx, x, M, N, B), mask);

    // over the frames of each utterance
    const auto sum = [&](ggml_tensor * t) {
        return ggml_reshape_3d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, t, 1, 0, 2, 3))), M, 1, B);
    };
    x = ggml_mul(ctx, ggml_sub(ctx, x, ggml_mul(ctx, sum(x), n)), mask);
    ggml_tensor * std_dev = ggml_sqrt(ctx, ggml_mul(ctx, sum(ggml_sqr(ctx, x)), n1));
    return ggml_div(ctx, x, ggml_scale_bias(ctx, std_dev, 1.0f, kStdGuard));
}

} // namespace vwedjat::cohere_transcribe_2
