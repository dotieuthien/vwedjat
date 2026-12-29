// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.

#pragma once

#include <ggml.h>

namespace vwedjat::layers {

struct LstmWeights {
    ggml_tensor * w_ih, * w_hh, * b_ih, * b_hh; // [in, 4 H], [H, 4 H], [4 H], [4 H]: gates i, f, g, o as torch.nn.LSTM
};

// One step of an LSTM layer for a batch: x [in, B], h_prev and c_prev [H, B] (contiguous).
// Returns h [H, B] and sets *c.
ggml_tensor * lstm_cell(ggml_context * ctx, const LstmWeights & w, ggml_tensor * x, ggml_tensor * h_prev,
                        ggml_tensor * c_prev, ggml_tensor ** c);

} // namespace vwedjat::layers
