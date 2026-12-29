// Copyright 2026 OpenMOSS and the HuggingFace Inc. team.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// The decoder of the MOSS audio tokenizer (MOSS-Audio-Tokenizer-Nano): frames of codes
// -> PCM. The codes of a frame choose a vector in each codebook; their sum goes through
// causal transformer stages, each followed by a patch that turns one token into several
// (4, 2, 2, 2, then 240 samples of two interleaved channels). A token attends to the
// tokens of the last `context` positions, itself included, so a stream is decoded chunk
// by chunk with the keys and values of that window kept per slot.
//
// A model that uses it writes the codec's hparams under "<prefix>codec." and its
// tensors under "codec.".

#pragma once

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vwedjat::layers {

struct MossCodecParams {
    struct Stage {
        uint32_t input_dim  = 0; // the stage's input projection: input_dim -> d_model
        uint32_t output_dim = 0; // its output projection: d_model -> output_dim
        uint32_t n_layers   = 0;
        uint32_t context    = 0; // positions a token attends to
        uint32_t patch      = 0; // tokens out per token, after the output projection
        float    rope_base  = 0; // the longest period of the positions' rotation
        float    norm_eps   = 0; // of the layer norms
    };

    uint32_t sample_rate = 0, samples_per_frame = 0, channels = 0;
    uint32_t n_codebooks = 0, codebook_size = 0, codebook_dim = 0, rvq_dim = 0, code_dim = 0;
    uint32_t d_model = 0, d_ff = 0, n_heads = 0;
    uint32_t first_patch = 0; // the patch before the first stage
    std::vector<Stage> stages;

    // tokens of stage `s` per frame of codes
    uint32_t tokens_per_frame(size_t s) const;

    // The hparams under `prefix` + "codec." (GGUF). Throws std::runtime_error for a
    // codec this code does not decode.
    static MossCodecParams load(const ModelLoader & ml, const std::string & prefix, uint32_t n_codebooks);
};

struct MossCodecWeights {
    struct Layer {
        ggml_tensor * attn_norm_w = nullptr, * attn_norm_b = nullptr, * ffn_norm_w = nullptr, * ffn_norm_b = nullptr;
        ggml_tensor * attn_qkv = nullptr, * attn_output = nullptr; // q, k, v in one; no biases
        ggml_tensor * ffn_up = nullptr, * ffn_down = nullptr;
        ggml_tensor * attn_scale = nullptr, * ffn_scale = nullptr; // layer scales
    };
    struct Stage {
        ggml_tensor * in = nullptr, * out = nullptr;
        std::vector<Layer> layers;
    };

    std::vector<ggml_tensor *> codebook, vq_out_w, vq_out_b; // per codebook: {codebook_dim, codebook_size}, -> rvq_dim
    ggml_tensor *              out_w = nullptr, * out_b = nullptr; // rvq_dim -> code_dim
    std::vector<Stage>         stages;

    // the tensors "codec.*" of a GGUF, the weight norm of the quantizer's projections folded
    static MossCodecWeights declare(ModelLoader & ml, const MossCodecParams & p);
};

class MossCodecDecoder {
public:
    // gr: the graph runner of the stage that decodes, which outlives the decoder; the
    // decoder builds its graph under the runner's default key. max_chunk_frames: the most
    // frames one decode() takes; it sizes the slots' caches.
    MossCodecDecoder(const MossCodecParams & p, const MossCodecWeights & w, GraphRunner & gr, int max_slots, int max_chunk_frames);
    ~MossCodecDecoder();
    MossCodecDecoder(const MossCodecDecoder &) = delete;
    MossCodecDecoder & operator=(const MossCodecDecoder &) = delete;

    // The next frames of the slot's stream, n_codebooks codes each, frame after frame ->
    // their samples_per_frame mono samples each (the channels averaged).
    std::vector<float> decode(int slot, const std::vector<int32_t> & codes);

    // The same for several slots in one graph, each slot once: a call costs more than the
    // frames it decodes, and the chunks share it. They need not be as long as each other.
    struct Chunk {
        int                          slot;
        const std::vector<int32_t> * codes; // the next frames of the slot's stream
    };
    std::vector<std::vector<float>> decode(const std::vector<Chunk> & chunks); // the samples of each chunk

    // the slot starts a new stream
    void reset_slot(int slot);

    // What the caches of one slot take on the device once it has decoded, for chunks of up
    // to max_chunk_frames: a model checks its limits against the device's memory with it.
    static size_t slot_bytes(const MossCodecParams & p, int max_chunk_frames);
    // and what a chunk of that length takes beside them while a call decodes it: its
    // attention masks, a row of a ring for each of its tokens
    static size_t chunk_bytes(const MossCodecParams & p, int max_chunk_frames);

private:
    struct Slot {
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        // per stage, per layer: the keys and values of the last positions, a ring
        std::vector<std::vector<ggml_tensor *>> k, v;
        std::vector<int64_t>                    pos; // per stage: tokens decoded
    };

    Slot &   slot_state(int slot); // allocates its caches the first time
    uint32_t ring(size_t stage) const;

    const MossCodecParams &  p_;
    const MossCodecWeights & w_;
    GraphRunner &            gr_;
    std::vector<Slot>        slots_;
    int                      max_chunk_frames_;
};

} // namespace vwedjat::layers
