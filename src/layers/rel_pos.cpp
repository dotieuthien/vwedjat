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

// Right-pads, then rolls the zeros to the front: Metal's PAD kernel rejects left padding.
ggml_tensor * pad(ggml_context * ctx, ggml_tensor * t, int lp0, int rp0, int lp1, int rp1) {
    ggml_tensor * r = ggml_pad_ext(ctx, t, 0, lp0 + rp0, 0, lp1 + rp1, 0, 0, 0, 0);
    if (lp0 == 0 && lp1 == 0) return r;
    return ggml_roll(ctx, r, lp0, lp1, 0, 0);
}

// Columns one row longer than the keys, read as columns of the keys' length, move
// column i down by i + 1.
ggml_tensor * rel_shift(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys, int64_t first_key) {
    const int64_t P = scores->ne[0], n = scores->ne[1];
    if (n_keys < P || first_key < 0 || first_key >= n_keys) {
        throw std::logic_error("rel_shift of " + std::to_string(P) + " positions to keys " + std::to_string(first_key) +
                               " .. " + std::to_string(n_keys));
    }
    ggml_tensor * t = pad(ctx, scores, 1, int(n_keys - P), 0, 0); // [n_keys + 1, n, r]
    return ggml_cont(ctx, ggml_view_3d(ctx, t, n_keys - first_key, n, t->ne[2], size_t(n_keys) * ggml_element_size(t), t->nb[2],
                                       size_t(first_key) * ggml_element_size(t)));
}

} // namespace vwedjat::layers
