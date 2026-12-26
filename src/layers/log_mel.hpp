// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Log-mel spectrogram on the CPU, as NeMo's FilterbankFeatures without normalization:
// pre-emphasis, centered STFT (n_fft / 2 zeros each side), Hann window centered in
// n_fft, power spectrum, mel filterbank, log(x + guard).

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace vwedjat::layers {

struct LogMelParams {
    uint32_t n_fft          = 0;     // a power of 2
    uint32_t hop_length     = 0;     // samples per frame
    uint32_t win_length     = 0;     // samples per STFT window, at most n_fft
    uint32_t n_mels         = 0;
    float    preemph        = 0.0f;
    float    log_zero_guard = 0.0f;  // log(mel + guard)
    bool     hann_periodic  = false; // false: symmetric Hann, as torch.hann_window(periodic=False)
};

class LogMel {
public:
    // fb: n_mels filters of n_fft / 2 + 1 bins, as mel_filter_bank() returns them
    LogMel(const LogMelParams & p, std::vector<float> fb);

    // Frames of audio[0, n), n_mels floats each, appended to `out`. pad_left: the
    // stream starts here (n_fft / 2 zeros in front); otherwise audio[0, n_fft / 2)
    // is the left context of the first frame. Returns the number of frames.
    int compute(const float * audio, size_t n, bool pad_left, std::vector<float> & out) const;

private:
    const LogMelParams               p_;
    const std::vector<float>         fb_;     // [n_mels][n_bins]
    std::vector<float>               window_; // [win_length]
    std::vector<std::pair<int, int>> swaps_;  // FFT bit reversal
    std::vector<float>               tw_re_, tw_im_;
    std::vector<int>                 fb_begin_, fb_end_; // nonzero span of each filter
};

// Each mel bin of an utterance to zero mean and unit variance over its frames, as NeMo's
// normalize = per_feature: (x - mean) / (std + 1e-5), the variance over n - 1. mel: n
// frames of n_mels floats, n >= 2.
void normalize_per_feature(std::vector<float> & mel, int64_t n_mels);

} // namespace vwedjat::layers
