// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from parakeet.cpp:
// Copyright (c) 2025 Jason Ni
// Licensed under the MIT License.
//
// Modified for vwedjat.
//
// NeMo's cache-aware FastConformer encoder, for the models built on it. The tensors keep
// NeMo's names ("encoder.pre_encode.*", "encoder.layers.N.*"); a model whose checkpoint
// spells them differently renames them (ModelLoader::rename).

#pragma once

#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vwedjat {

class GraphRunner;

namespace layers {

struct FastConformerParams {
    uint32_t n_mels         = 0;
    uint32_t n_layer        = 0;
    uint32_t n_embd         = 0;     // d_model
    uint32_t n_head         = 0;
    uint32_t n_ff           = 0;     // d_ff
    uint32_t conv_kernel    = 0;     // depthwise conv of the conformer conv module
    uint32_t subsampling    = 1;
    uint32_t sub_channels   = 0;     // channels of the subsampling convs
    uint32_t pos_emb_max    = 0;     // relative positions: 2 * pos_emb_max - 1
    uint32_t left_context   = 0;     // encoder frames of attention cache
    uint32_t right_context  = 0;     // encoder frames of lookahead
    bool     xscaling       = false; // scale the subsampled input by sqrt(d_model)

    // NeMo's cache-aware streaming geometry (CacheAwareStreamingConfig), fixed by the
    // subsampling: a chunk after the first re-reads `pre_encode_cache` mel frames of the
    // previous one and drops the `drop_extra` encoder frames they produce.
    uint32_t pre_encode_cache = 9;
    uint32_t drop_extra       = 2;

    // encoder frames per streaming step
    int64_t chunk_enc() const { return int64_t(right_context) + 1; }
    // new mel frames per streaming step: (right context + 1) encoder frames
    int64_t chunk_frames() const { return chunk_enc() * subsampling; }
    // mel frames the encoder reads per step: the causal first chunk, then overlap + new frames
    int64_t first_chunk_mel() const { return 1 + int64_t(subsampling) * right_context; }
    int64_t chunk_mel() const { return pre_encode_cache + chunk_frames(); }
    // zero mel frames in front of a stream, which make its first chunk as long as the others
    int64_t first_pad() const { return chunk_mel() - first_chunk_mel(); }
    // mel bins left after the subsampling convs (stride 2 each, causal padding)
    int64_t sub_bins() const;
};

//
// weights (pointers into the model's vwedjat::Weights; null when loaded without weights)
//

struct ConformerLayer {
    ggml_tensor * ff1_norm_w, * ff1_norm_b, * ff1_up, * ff1_down;     // macaron feed-forward 1
    ggml_tensor * att_norm_w, * att_norm_b;
    ggml_tensor * q, * k, * v, * out, * pos;                          // rel-pos MHSA, no biases
    ggml_tensor * pos_bias_u, * pos_bias_v;                           // [head_dim, n_head]
    ggml_tensor * conv_norm_w, * conv_norm_b;
    ggml_tensor * pw1, * dw, * pw2;                                   // pointwise (GLU), depthwise (causal), pointwise
    ggml_tensor * dw_norm_w, * dw_norm_b;                             // "conv.batch_norm" in the file, but a LayerNorm
    ggml_tensor * ff2_norm_w, * ff2_norm_b, * ff2_up, * ff2_down;     // feed-forward 2
    ggml_tensor * out_norm_w, * out_norm_b;
};

// Relative positional encoding, as transformers computes it (no checkpoint needs to store
// it): row r is position max_len - 1 - r, interleaved sin / cos of position * 10000^(-2i/d).
// ggml shape {d, 2 * max_len - 1}.
std::vector<float> rel_pos_encoding(int64_t d, int64_t max_len);

struct FastConformerWeights {
    ggml_tensor * sub_conv_w[5] = {}, * sub_conv_b[5] = {};           // pre_encode.conv.{0,2,3,5,6}
    ggml_tensor * sub_out_w = nullptr, * sub_out_b = nullptr;
    ggml_tensor * pos_emb   = nullptr;                                // [n_embd, 2 * pos_emb_max - 1]
    std::vector<ConformerLayer> layers;

    static FastConformerWeights declare(ModelLoader & ml, const FastConformerParams & p);
};

// What follows the last conformer block in the encoder's graph, the model's own. All null:
// the encoder returns its frames as they are.
struct FastConformerHead {
    ggml_tensor * prompt_w[2] = {}, * prompt_b[2] = {};               // [frame ; one-hot prompt] -> MLP -> frame
    uint32_t      n_prompts = 0;
    ggml_tensor * proj_w = nullptr, * proj_b = nullptr;               // frame -> out_dim floats
    uint32_t      out_dim = 0;                                        // floats per frame returned; n_embd without proj
};

// One stream's chunk for the encoder.
struct FastConformerInput {
    int           slot         = 0;
    const float * mel          = nullptr; // the chunk's mel frames, n_mels each
    int           cache_filled = 0;       // encoder frames already in this slot's cache
    int           prompt       = -1;      // prompt id for the head's prompt MLP, -1 for none
    bool          first        = false;   // mel starts with the stream's first chunk: first_pad() zero frames, then its frames
};

// The relative shift of Transformer-XL (NeMo's rel_shift), for keys oldest first. scores
// [n_pos, n_frames, r]: column i holds frame i's scores for n_pos keys in a row, oldest first;
// a frame's keys start a row after those of the frame before, frame 0's at row 1. Returns
// [n_keys, n_frames, r] with the scores at their keys' rows, without those past the last
// key; the other pairs get a zero or a neighbour's score, for a mask to drop.
// n_keys >= n_pos.
ggml_tensor * rel_shift(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys);

// Cache-aware FastConformer, the same number of chunks of each of several streams per call.
// Keeps the attention K/V and conv caches of `max_slots` streams on the device; a call takes
// up to `max_batch` of them.
class FastConformer {
public:
    // model: the model's name, which starts the error messages. `p` and `w` outlive the
    // object; the caches go on the device of `gr`.
    FastConformer(std::string model, const FastConformerParams & p, const FastConformerWeights & w,
                  const FastConformerHead & head, GraphRunner & gr, int max_slots, int max_batch);
    ~FastConformer();
    FastConformer(const FastConformer &) = delete;
    FastConformer & operator=(const FastConformer &) = delete;

    // One graph for the items' chunks; the streams can be at different points. At most one
    // item per slot. n_chunks: chunks of each item, chunk_mel() mel frames every
    // chunk_frames() from item.mel; the weights are read once for all of them, and a chunk
    // gives what it gives in a call of its own, up to rounding. out: for item i,
    // n_chunks * chunk_enc() frames of out_dim() floats, as the head leaves them, from
    // i * n_chunks * chunk_enc() * out_dim().
    void forward(const std::vector<FastConformerInput> & items, std::vector<float> & out, int n_chunks = 1);

    // A new stream starts in this slot. ring_block: the block of the attention cache its first
    // chunk goes to. Every position gives the same stream up to rounding; streams start at 0 so
    // that a stream repeats exactly.
    void reset_slot(int slot, int ring_block = 0);

    // floats per frame that forward() returns
    int64_t out_dim() const { return out_dim_; }

private:
    void precompute();
    void build(int64_t B, int64_t N, bool fuse, uint64_t key);

    std::string                  model_;
    const FastConformerParams &  p_;
    const FastConformerWeights & w_;
    FastConformerHead            head_;
    int64_t                      out_dim_;
    GraphRunner &         gr_;
    int                   max_slots_;
    int                   max_batch_;          // items in one forward()
    struct Graph {                             // the allocated graph of a shape
        uint64_t      key        = 0;
        uint64_t      generation = 0;          // the runner's, for the key, when it was allocated
        uint64_t      used       = 0;          // the call that last ran it
        ggml_cgraph * gf         = nullptr;
        ggml_tensor * mel_in = nullptr, * mask = nullptr, * slots = nullptr;
        ggml_tensor * k_rows = nullptr, * v_rows = nullptr, * pos_ids = nullptr; // the items' places in their rings
        ggml_tensor * sub_mask[2] = {nullptr, nullptr};                          // zeroes the history of first chunks
        ggml_tensor * onehot = nullptr, * out = nullptr;
    };
    std::map<uint64_t, Graph> graphs_;
    uint64_t                  calls_ = 0;
    ggml_context *        ctx_ = nullptr;      // state tensors
    ggml_backend_buffer_t buf_ = nullptr;      // on the runner's device
    struct LayerState {
        ggml_tensor * k, * v;                  // [n_embd, kv, max_slots] projected keys / values of the last kv = left_context +
                                               // chunk frames, a ring of chunks; a slot's row is [head_dim, kv, n_head] for k,
                                               // [kv, head_dim, n_head] for v
        ggml_tensor * conv;                    // [n_embd, conv_kernel - 1, max_slots] depthwise conv inputs
        ggml_tensor * pos;                     // [head_dim, rows, n_head] linear_pos(pos_emb window), chunk-invariant
    };
    std::vector<LayerState> state_;
    std::vector<int>        block_;            // per slot: the ring block its next chunk overwrites
};

} // namespace layers
} // namespace vwedjat
