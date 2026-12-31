// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Audio -> log-mel frames on the CPU, as NeMo's FilterbankFeatures without normalization:
// pre-emphasis, centered STFT (n_fft / 2 zeros each side), a window centered in n_fft
// (Hann, or the one the checkpoint stores), power spectrum, mel filterbank, log(x + guard).
// The filterbank is the caller's: the checkpoint's, or mel_filter_bank() of layers/mel.hpp.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat::layers {

struct NemoFeaturesParams {
    uint32_t sample_rate    = 0;
    uint32_t n_mels         = 0;
    uint32_t n_fft          = 0;
    uint32_t hop_length     = 0;     // samples per mel frame (window_stride * sample_rate)
    uint32_t win_length     = 0;     // samples per STFT window (window_size * sample_rate)
    float    preemph        = 0.0f;
    float    dither         = 0.0f;  // training only; streaming inference adds none
    float    log_zero_guard = 0.0f;  // log(mel + guard)
    bool     hann_periodic  = false; // false: symmetric Hann, as torch.hann_window(periodic=False)
};

class NemoFeatures {
public:
    // model: the model's name, which starts the error messages. fb: the mel filterbank,
    // [n_mels][n_fft / 2 + 1]. `p` and `fb` outlive the object. window: the checkpoint's
    // own, win_length floats, for a model trained on a window that is not the computed one;
    // null computes the Hann window `p` describes.
    NemoFeatures(const std::string & model, const NemoFeaturesParams & p, const std::vector<float> & fb,
                 const std::vector<float> * window = nullptr);

    // Frames of audio[0, n), n_mels floats each, appended to `out`. pad_left: the
    // stream starts here (n_fft / 2 zeros in front); otherwise audio[0, n_fft / 2)
    // is the left context of the first frame. Returns the number of frames.
    int compute(const float * audio, size_t n, bool pad_left, std::vector<float> & out) const;

private:
    const NemoFeaturesParams &        p_;
    const std::vector<float> &        fb_;     // [n_mels][n_bins]
    std::vector<float>                window_; // [win_length]
    std::vector<std::pair<int, int>>  swaps_;  // FFT bit reversal
    std::vector<float>                tw_re_, tw_im_;
    std::vector<int>                  fb_begin_, fb_end_; // nonzero span of each filter
};

} // namespace vwedjat::layers
