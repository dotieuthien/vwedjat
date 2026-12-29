// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Relative positions for the attention of a conformer (Transformer-XL style, as NeMo's
// RelPositionMultiHeadAttention): the sinusoidal table and the shift that puts a frame's
// position scores on its keys.

#pragma once

#include <ggml.h>

#include <cstdint>
#include <vector>

namespace vwedjat::layers {

// Relative positional encoding, as transformers computes it (no checkpoint needs to store
// it): row r is position max_len - 1 - r, interleaved sin / cos of position * 10000^(-2i/d).
// ggml shape {d, 2 * max_len - 1}.
std::vector<float> rel_pos_encoding(int64_t d, int64_t max_len);

// Zero padding before (lp) and after (rp) along the first two dims.
ggml_tensor * pad(ggml_context * ctx, ggml_tensor * t, int lp0, int rp0, int lp1, int rp1);

// The relative shift of Transformer-XL (NeMo's rel_shift), for keys oldest first. scores
// [n_pos, n_frames, r]: column i holds frame i's scores for n_pos keys in a row, oldest first;
// a frame's keys start a row after those of the frame before, frame 0's at row 1. Returns
// [n_keys, n_frames, r] with the scores at their keys' rows, without those past the last
// key; the other pairs get a zero or a neighbour's score, for a mask to drop.
// n_keys >= n_pos. Pads the scores to n_keys + 1 rows, a row in front and the rest behind.
ggml_tensor * rel_shift(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys);

// The shift of scores that already have those n_keys + 1 rows, [n_keys + 1, n_frames, r]:
// returns [n_keys - first_key, n_frames, r], the keys from first_key on.
//
// Whole utterances (n frames that attend to each other): n_keys = 2 n and first_key = n
// give [n, n, r], key j of frame i with the score of position i - j, from scores whose row p
// is position n - p. Rows 0 and 2 n are not read, so a caller that scores the positions
// n .. -n has the shape without a pad, whatever those two rows hold.
//
// copy = false returns the shifted scores as a view, whose columns do not follow each other
// in memory: for an op that reads strides (an addition), which then saves the copy.
ggml_tensor * rel_shift_padded(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys, int64_t first_key = 0, bool copy = true);

} // namespace vwedjat::layers
