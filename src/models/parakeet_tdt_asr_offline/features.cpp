// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from Hugging Face transformers (Apache-2.0):
// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
//
// Modified for vwedjat.
//
// Front end on the CPU, as NeMo's FilterbankFeatures: pre-emphasis, centered STFT (n_fft / 2
// zeros each side), Hann window centered in n_fft, radix-2 FFT, power spectrum, mel
// filterbank, log(x + guard), then each mel bin normalized over the utterance.

#include "models/parakeet_tdt_asr_offline/parakeet_tdt_asr_offline.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat::parakeet_tdt_asr_offline {

namespace {

constexpr float kPi = 3.14159265358979323846f;

// Bit-reversal swaps and, for each stage of length len, its len / 2 twiddles at
// offset len / 2 - 1, each block's twiddles from one recurrence (cur *= w) restarted at 1.
void make_fft_tables(int n, std::vector<std::pair<int, int>> & swaps, std::vector<float> & tw_re,
                     std::vector<float> & tw_im) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) swaps.emplace_back(i, j);
    }
    tw_re.assign(size_t(n - 1), 0.0f);
    tw_im.assign(size_t(n - 1), 0.0f);
    for (int len = 2; len <= n; len <<= 1) {
        const float ang = -2.0f * kPi / float(len);
        const float wre = std::cos(ang), wim = std::sin(ang);
        float cur_re = 1.0f, cur_im = 0.0f;
        const int off = len / 2 - 1;
        for (int k = 0; k < len / 2; k++) {
            tw_re[off + k] = cur_re;
            tw_im[off + k] = cur_im;
            const float nre = cur_re * wre - cur_im * wim;
            const float nim = cur_re * wim + cur_im * wre;
            cur_re = nre;
            cur_im = nim;
        }
    }
}

void fft_inplace(const std::vector<std::pair<int, int>> & swaps, const std::vector<float> & tw_re_all,
                 const std::vector<float> & tw_im_all, std::vector<float> & re, std::vector<float> & im) {
    const int n = int(re.size());
    for (const auto & s : swaps) {
        std::swap(re[s.first], re[s.second]);
        std::swap(im[s.first], im[s.second]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len / 2;
        const float * tw_re = tw_re_all.data() + (half - 1);
        const float * tw_im = tw_im_all.data() + (half - 1);
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; k++) {
                const float ur = re[i + k], ui = im[i + k];
                const float vr = re[i + k + half] * tw_re[k] - im[i + k + half] * tw_im[k];
                const float vi = re[i + k + half] * tw_im[k] + im[i + k + half] * tw_re[k];
                re[i + k]        = ur + vr;
                im[i + k]        = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
            }
        }
    }
}

} // namespace

void normalize_per_feature(std::vector<float> & mel, int64_t n_mels) {
    const int64_t n = int64_t(mel.size()) / n_mels;
    if (n < 2 || int64_t(mel.size()) != n * n_mels) {
        throw std::logic_error("normalize_per_feature: " + std::to_string(mel.size()) + " floats are not 2 or more frames of " +
                               std::to_string(n_mels));
    }
    for (int64_t m = 0; m < n_mels; ++m) {
        double sum = 0.0;
        for (int64_t t = 0; t < n; ++t) sum += mel[size_t(t * n_mels + m)];
        const double mean = sum / double(n);
        double sq = 0.0;
        for (int64_t t = 0; t < n; ++t) {
            const double x = mel[size_t(t * n_mels + m)] - mean;
            sq += x * x;
        }
        const double scale = 1.0 / (std::sqrt(sq / double(n - 1)) + 1e-5);
        for (int64_t t = 0; t < n; ++t) mel[size_t(t * n_mels + m)] = float((mel[size_t(t * n_mels + m)] - mean) * scale);
    }
}

Features::Features(const Shared & s) : p_(s.p), fb_(s.mel_fb) {
    const int n_fft = int(p_.n_fft), win = int(p_.win_length), n_bins = n_fft / 2 + 1;
    if (n_fft <= 1 || (n_fft & (n_fft - 1)) != 0) {
        throw std::runtime_error("parakeet-tdt-asr-offline: n_fft = " + std::to_string(n_fft) + " is not a power of 2");
    }
    if (win <= 1 || win > n_fft || p_.hop_length == 0) {
        throw std::runtime_error("parakeet-tdt-asr-offline: a window of " + std::to_string(win) + " samples every " +
                                 std::to_string(p_.hop_length) + " does not fit n_fft " + std::to_string(n_fft));
    }
    if (fb_.size() != size_t(n_bins) * p_.n_mels) {
        throw std::runtime_error("parakeet-tdt-asr-offline: mel filterbank has " + std::to_string(fb_.size()) +
                                 " values, expected " + std::to_string(size_t(n_bins) * p_.n_mels));
    }

    const float denom = p_.hann_periodic ? float(win) : float(win - 1);
    window_.resize(size_t(win));
    for (int i = 0; i < win; i++) window_[i] = 0.5f * (1.0f - std::cos(2.0f * kPi * float(i) / denom));

    make_fft_tables(n_fft, swaps_, tw_re_, tw_im_);

    // A filter's dot product over its nonzero span only adds exact zeros less,
    // so the sum is unchanged.
    fb_begin_.assign(p_.n_mels, 0);
    fb_end_.assign(p_.n_mels, 0);
    for (uint32_t m = 0; m < p_.n_mels; m++) {
        const float * row = fb_.data() + size_t(m) * n_bins;
        int b = 0, e = n_bins;
        while (b < n_bins && row[b] == 0.0f) b++;
        while (e > b && row[e - 1] == 0.0f) e--;
        fb_begin_[m] = b;
        fb_end_[m]   = e;
    }
}

int64_t Features::compute(const std::vector<float> & pcm, std::vector<float> & mel) const {
    mel.clear();
    // The centered STFT gives one more frame, which starts past the last whole hop: the
    // reference leaves it out of an utterance's length.
    const int64_t n = int64_t(pcm.size() / p_.hop_length);
    if (n < 2) return 0;

    const int n_fft = int(p_.n_fft), win = int(p_.win_length);
    const int n_bins = n_fft / 2 + 1, n_mels = int(p_.n_mels);

    // pre-emphasis on the raw signal, before padding; the first sample is kept
    const size_t first = size_t(n_fft / 2);
    std::vector<float> padded(pcm.size() + size_t(n_fft), 0.0f);
    std::copy(pcm.begin(), pcm.end(), padded.begin() + std::ptrdiff_t(first));
    if (p_.preemph != 0.0f) {
        for (size_t i = pcm.size(); i-- > 1;) padded[first + i] -= p_.preemph * pcm[i - 1];
    }

    std::vector<float> re(static_cast<size_t>(n_fft)), im(static_cast<size_t>(n_fft));
    const int woff = (n_fft - win) / 2; // window centered in the n_fft frame, as torch.stft
    mel.resize(size_t(n) * p_.n_mels);
    for (int64_t f = 0; f < n; f++) {
        std::fill(re.begin(), re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        const float * x = padded.data() + size_t(f) * p_.hop_length + woff;
        for (int i = 0; i < win; i++) re[woff + i] = x[i] * window_[i];

        fft_inplace(swaps_, tw_re_, tw_im_, re, im);

        float * power = re.data();
        for (int k = 0; k < n_bins; k++) power[k] = re[k] * re[k] + im[k] * im[k];
        float * dst = mel.data() + size_t(f) * p_.n_mels;
        for (int m = 0; m < n_mels; m++) {
            const float * row = fb_.data() + size_t(m) * n_bins;
            float acc = 0.0f;
            for (int k = fb_begin_[m]; k < fb_end_[m]; k++) acc += row[k] * power[k];
            dst[m] = std::log(acc + p_.log_zero_guard);
        }
    }
    normalize_per_feature(mel, p_.n_mels);
    return n;
}

} // namespace vwedjat::parakeet_tdt_asr_offline
