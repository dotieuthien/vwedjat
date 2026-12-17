// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.

#include "layers/lstm.hpp"

namespace vwedjat::layers {

ggml_tensor * lstm_cell(ggml_context * ctx, const LstmWeights & w, ggml_tensor * x, ggml_tensor * h_prev,
                        ggml_tensor * c_prev, ggml_tensor ** c) {
    const int64_t H = h_prev->ne[0], B = h_prev->ne[1];
    ggml_tensor * ih    = ggml_add(ctx, ggml_mul_mat(ctx, w.w_ih, x), w.b_ih);
    ggml_tensor * hh    = ggml_add(ctx, ggml_mul_mat(ctx, w.w_hh, h_prev), w.b_hh);
    ggml_tensor * gates = ggml_add(ctx, ih, hh); // [4 H, B]
    // H rows of each column, from row `first`
    auto rows = [&](int64_t first) {
        return ggml_cont(ctx, ggml_view_2d(ctx, gates, H, B, gates->nb[1], size_t(first) * ggml_element_size(gates)));
    };
    ggml_tensor * ig = ggml_sigmoid(ctx, rows(0));
    ggml_tensor * fg = ggml_sigmoid(ctx, rows(H));
    ggml_tensor * gg = ggml_tanh(ctx, rows(2 * H));
    ggml_tensor * og = ggml_sigmoid(ctx, rows(3 * H));
    *c = ggml_add(ctx, ggml_mul(ctx, fg, c_prev), ggml_mul(ctx, ig, gg));
    return ggml_mul(ctx, og, ggml_tanh(ctx, *c));
}

} // namespace vwedjat::layers
