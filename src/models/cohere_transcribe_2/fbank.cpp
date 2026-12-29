// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Log-mel features as the model's feature extractor computes them on the CPU: dither,
// pre-emphasis, centered STFT with a Hann window, Slaney mel filters, log, then zero mean and
// unit variance per mel bin over the utterance.
//
// The dither is noise of 1e-5 whose generator is seeded with the number of samples, so an
// utterance always gets the same: it is part of the features, and it is what stands in for a
// signal in digital silence. dither() draws what torch.randn does on a CPU.

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include "layers/mel.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace vwedjat::cohere_transcribe_2 {

namespace {

constexpr double kPi          = 3.14159265358979323846;
constexpr float  kLogGuard    = 1.0f / (1 << 24);
constexpr float  kStdGuard    = 1e-5f;
constexpr size_t kNormalBlock = 16; // torch turns 16 uniform values at a time into normal ones

// torch.randn(n) of a CPU generator seeded with n, n >= 16
std::vector<float> dither(size_t n) {
    std::mt19937 gen{uint32_t(n)};
    const auto uniform = [&] { return float(gen() & 0xFFFFFFu) * (1.0f / (1 << 24)); };
    const auto to_normal = [](float * x) { // Box-Muller, 8 pairs
        for (size_t j = 0; j < kNormalBlock / 2; ++j) {
            const float u1 = 1.0f - x[j], u2 = x[j + kNormalBlock / 2];
            const float radius = std::sqrt(-2.0f * std::log(u1)), theta = float(2.0 * kPi) * u2;
            x[j]                    = radius * std::cos(theta);
            x[j + kNormalBlock / 2] = radius * std::sin(theta);
        }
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

} // namespace

Fbank::Fbank(const Params & p) : p_(p) {
    const int n = int(p.n_fft), win = int(p.win_length), bins = n / 2 + 1;
    if (n < 2 || (n & (n - 1)) != 0 || win < 2 || win > n || p.hop_length == 0 || p.n_mels == 0) {
        throw std::runtime_error("cohere-transcribe-2: features with n_fft " + std::to_string(n) + ", win_length " +
                                 std::to_string(win) + ", hop_length " + std::to_string(p.hop_length) + ", " +
                                 std::to_string(p.n_mels) + " mel bins: n_fft must be a power of 2, no shorter than the "
                                 "window, and none may be 0");
    }
    window_.assign(size_t(n), 0.0f);
    for (int i = 0; i < win; ++i) {
        window_[size_t((n - win) / 2 + i)] = float(0.5 * (1.0 - std::cos(2.0 * kPi * i / (win - 1))));
    }
    mel_ = layers::mel_filter_bank(bins, p.n_mels, 0.0, p.sample_rate / 2.0, p.sample_rate, layers::MelNorm::Slaney,
                                   layers::MelScale::Slaney);
    for (uint32_t m = 0; m < p.n_mels; ++m) {
        const float * row = mel_.data() + size_t(m) * size_t(bins);
        int first = 0, last = bins;
        while (first < bins && row[first] == 0.0f) ++first;
        while (last > first && row[last - 1] == 0.0f) --last;
        mel_range_.emplace_back(first, last);
    }
    for (int k = 0; k < n / 2; ++k) {
        twiddle_re_.push_back(float(std::cos(-2.0 * kPi * k / n)));
        twiddle_im_.push_back(float(std::sin(-2.0 * kPi * k / n)));
    }
    reversed_.assign(size_t(n), 0);
    for (int i = 1; i < n; ++i) reversed_[size_t(i)] = (reversed_[size_t(i / 2)] / 2) | ((i & 1) ? n / 2 : 0);
}

std::vector<float> Fbank::compute(const std::vector<float> & pcm) const {
    const int64_t T = p_.mel_frames(int64_t(pcm.size())), M = p_.n_mels;
    if (T < 2 || pcm.size() < kNormalBlock) return {};
    const int n = int(p_.n_fft), bins = n / 2 + 1;

    // dither, then pre-emphasis, between the n_fft / 2 zeros a centered STFT puts around
    std::vector<float> x(pcm.size() + size_t(n), 0.0f);
    {
        float * y = x.data() + n / 2;
        std::copy(pcm.begin(), pcm.end(), y);
        if (p_.dither > 0.0f) {
            const std::vector<float> noise = dither(pcm.size());
            for (size_t i = 0; i < pcm.size(); ++i) y[i] += p_.dither * noise[i];
        }
        for (size_t i = pcm.size(); i-- > 1;) y[i] -= p_.preemph * y[i - 1];
    }

    std::vector<float> out(size_t(T * M)), re(static_cast<size_t>(n)), im(static_cast<size_t>(n));
    for (int64_t t = 0; t < T; ++t) {
        const float * frame = x.data() + t * int64_t(p_.hop_length);
        for (int i = 0; i < n; ++i) {
            const size_t j = size_t(reversed_[size_t(i)]);
            re[size_t(i)] = frame[j] * window_[j];
            im[size_t(i)] = 0.0f;
        }
        for (int half = 1; half < n; half *= 2) { // radix-2 FFT
            const int step = n / (2 * half);
            for (int i = 0; i < n; i += 2 * half) {
                for (int k = 0; k < half; ++k) {
                    const size_t a = size_t(i + k), b = a + size_t(half);
                    const float wr = twiddle_re_[size_t(k * step)], wi = twiddle_im_[size_t(k * step)];
                    const float br = re[b] * wr - im[b] * wi, bi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
        }
        for (int k = 0; k < bins; ++k) re[size_t(k)] = re[size_t(k)] * re[size_t(k)] + im[size_t(k)] * im[size_t(k)];
        for (int64_t m = 0; m < M; ++m) {
            const float * filter = mel_.data() + m * bins;
            float sum = 0.0f;
            for (int k = mel_range_[size_t(m)].first; k < mel_range_[size_t(m)].second; ++k) sum += filter[k] * re[size_t(k)];
            out[size_t(t * M + m)] = std::log(sum + kLogGuard);
        }
    }

    for (int64_t m = 0; m < M; ++m) {
        double mean = 0.0, var = 0.0;
        for (int64_t t = 0; t < T; ++t) mean += out[size_t(t * M + m)];
        mean /= double(T);
        for (int64_t t = 0; t < T; ++t) {
            const double d = out[size_t(t * M + m)] - mean;
            var += d * d;
        }
        const float scale = 1.0f / (float(std::sqrt(var / double(T - 1))) + kStdGuard);
        for (int64_t t = 0; t < T; ++t) out[size_t(t * M + m)] = (out[size_t(t * M + m)] - float(mean)) * scale;
    }
    return out;
}

} // namespace vwedjat::cohere_transcribe_2
