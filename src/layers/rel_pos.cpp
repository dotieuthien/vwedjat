// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from parakeet.cpp:
// Copyright (c) 2025 Jason Ni
// Licensed under the MIT License.
//
// Modified for vwedjat.

#include "layers/rel_pos.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::layers {

std::vector<float> rel_pos_encoding(int64_t d, int64_t max_len) {
    // float32 throughout, as transformers' relative positional encodings
    std::vector<float> inv_freq(size_t(d / 2));
    for (int64_t i = 0; i < d / 2; ++i) inv_freq[size_t(i)] = 1.0f / std::pow(10000.0f, float(2 * i) / float(d));
    std::vector<float> pe(size_t(d * (2 * max_len - 1)));
    for (int64_t r = 0; r < 2 * max_len - 1; ++r) {
        const float pos = float(max_len - 1 - r);
        for (int64_t i = 0; i < d / 2; ++i) {
            const float x = pos * inv_freq[size_t(i)];
            pe[size_t(r * d + 2 * i)]     = std::sin(x);
            pe[size_t(r * d + 2 * i + 1)] = std::cos(x);
        }
    }
    return pe;
}

ggml_tensor * pad(ggml_context * ctx, ggml_tensor * t, int lp0, int rp0, int lp1, int rp1) {
    return ggml_pad_ext(ctx, t, lp0, rp0, lp1, rp1, 0, 0, 0, 0);
}

ggml_tensor * rel_shift(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys, int64_t first_key, bool copy) {
    const int64_t P = scores->ne[0];
    if (n_keys < P) {
        throw std::logic_error("rel_shift of " + std::to_string(P) + " positions to " + std::to_string(n_keys) + " keys");
    }
    return rel_shift_padded(ctx, pad(ctx, scores, 1, int(n_keys - P), 0, 0), n_keys, first_key, copy);
}

// Columns one row longer than the keys, read as columns of the keys' length, move
// column i down by i + 1.
ggml_tensor * rel_shift_padded(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys, int64_t first_key, bool copy) {
    const int64_t n = scores->ne[1];
    if (scores->ne[0] != n_keys + 1 || first_key < 0 || first_key >= n_keys) {
        throw std::logic_error("rel_shift of " + std::to_string(scores->ne[0]) + " rows to keys " + std::to_string(first_key) +
                               " .. " + std::to_string(n_keys));
    }
    ggml_tensor * shifted = ggml_view_3d(ctx, scores, n_keys - first_key, n, scores->ne[2], size_t(n_keys) * ggml_element_size(scores),
                                         scores->nb[2], size_t(first_key) * ggml_element_size(scores));
    return copy ? ggml_cont(ctx, shifted) : shifted;
}

} // namespace vwedjat::layers
