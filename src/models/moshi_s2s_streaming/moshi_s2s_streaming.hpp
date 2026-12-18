// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// Moshi speech-to-speech internals, shared by the files of this folder:
//   moshi_s2s_streaming.cpp  hparams, pipeline, stage runners, frame alignment, vocab
//   lm.cpp                   Temporal Transformer + text head, DepFormer
//   mimi.cpp                 Mimi codec: SEANet, transformer, RVQ, per-slot histories
//   attention.cpp            attention over a ring of K/V per slot, RoPE

#pragma once

#include <vwedjat/model_runner.hpp>

#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vwedjat {

class GraphRunner;

namespace moshi_s2s_streaming {

// The Mimi codec of mimi.version 1 (24 kHz, 12.5 Hz frames, 8 codebooks of 2048 codes).
// The GGUF stores no Mimi hparams: the version fixes them, and load() checks every
// weight shape against them.
struct MimiParams {
    static constexpr uint32_t sample_rate   = 24000;
    static constexpr int64_t  frame_samples = 1920;  // one 12.5 Hz frame
    static constexpr int      n_q           = 8;
    static constexpr int      card          = 2048;
    static constexpr int64_t  dim           = 512;   // transformer width and latent size
    static constexpr int64_t  codebook_dim  = 256;
    static constexpr int64_t  n_filters     = 64;    // SEANet channels at the waveform end
    static constexpr int64_t  ff_dim        = 2048;
    static constexpr int      n_layers      = 8;
    static constexpr int      n_heads       = 8;
    static constexpr int      context       = 250;   // 25 Hz steps of attention cache
};

// The language model, as the moshi.* keys of the GGUF give it.
struct Params {
    uint32_t dim       = 0;
    uint32_t text_card = 0; // text vocabulary; text_card is also the initial text token
    uint32_t card      = 0; // codes per audio codebook; card is also the initial audio token
    uint32_t n_q       = 0; // audio codebooks in the input: assistant then user
    uint32_t dep_q     = 0; // audio codebooks generated per step
    uint32_t n_layers  = 0;
    uint32_t n_heads   = 0;
    uint32_t context   = 0; // positions of the Temporal Transformer's K/V ring
    uint32_t ffn_dim   = 0; // hidden size of the gated feed-forward
    uint32_t dep_dim       = 0;
    uint32_t dep_layers    = 0;
    uint32_t dep_heads     = 0;
    uint32_t dep_ffn_dim   = 0;
    uint32_t acoustic_delay = 0; // frames codebooks 1.. lag codebook 0

    int n_inputs() const { return 1 + int(n_q); }       // text + every audio codebook
    int n_outputs() const { return 1 + int(dep_q); }    // text + the generated codebooks
    // F32 K and V of the Temporal Transformer for one slot
    uint64_t kv_bytes() const { return 2ull * n_layers * context * dim * sizeof(float); }
};

struct LayerWeights {
    ggml_tensor * norm1    = nullptr; // RMS norm scale
    ggml_tensor * in_proj  = nullptr; // [dim] -> [3 dim]: q, k, v
    ggml_tensor * out_proj = nullptr;
    ggml_tensor * norm2    = nullptr;
    ggml_tensor * ff_in    = nullptr; // [dim] -> [2 ffn]: SiLU gate, value
    ggml_tensor * ff_out   = nullptr;
};

struct LmWeights {
    ggml_tensor *              text_emb    = nullptr;
    ggml_tensor *              text_linear = nullptr;
    ggml_tensor *              out_norm    = nullptr;
    std::vector<ggml_tensor *> emb;    // one per input audio codebook
    std::vector<LayerWeights>  layers;

    // DepFormer: weights of its own per generated codebook
    struct Step {
        ggml_tensor *             linear_in  = nullptr; // Temporal hidden -> dep_dim
        ggml_tensor *             linear_out = nullptr; // dep_dim -> card logits
        ggml_tensor *             emb        = nullptr; // the previous token: text at step 0, else audio
        std::vector<LayerWeights> layers;
    };
    std::vector<Step> steps;

    static LmWeights declare(ModelLoader & ml, const Params & p);
};

// Mimi's tensors by the names the graph code uses (the GGUF's, without "mimi.").
struct MimiWeights {
    std::unordered_map<std::string, ggml_tensor *> tensors;

    ggml_tensor * get(const std::string & name) const; // std::logic_error when not declared

    static MimiWeights declare(ModelLoader & ml);
};

struct Shared {
    Params                   p;
    LmWeights                lm;
    MimiWeights              mimi;
    std::vector<std::string> pieces;          // SentencePiece pieces, by text token id
    ggml_backend_dev_t       device = nullptr; // null: loaded without weights
};

// The delays between Moshi's token streams, on the CPU. Codebooks 1.. of both speakers
// lag codebook 0 by one frame, so the LM reads codebook 0 of a frame together with
// codebooks 1.. of the frame before, and the frame it outputs at step t is complete only
// after step t + 1. Step 0 reads only initial tokens and outputs nothing: N input frames
// give max(0, N - 1) output frames.
class FrameAligner {
public:
    FrameAligner(int dep_q, int32_t text_init, int32_t audio_init);

    void    reset();
    int64_t position() const { return t_; }

    // The 1 + 2 dep_q tokens the LM reads at this step, given the user's codes U[t]:
    // text, assistant codebooks, user codebooks.
    const std::vector<int32_t> & input(const std::vector<int32_t> & user);

    // Records the step's raw output G[t] (text + dep_q codes) and returns output frame
    // t - 1, aligned: text and codebook 0 of G[t - 1], codebooks 1.. of G[t]. Empty at t = 0.
    std::vector<int32_t> commit(const std::vector<int32_t> & generated);

private:
    int                  n_;
    int32_t              text_init_, audio_init_;
    std::vector<int32_t> frame_;    // the LM's next input
    std::vector<int32_t> user_;     // U[t], from input()
    std::vector<int32_t> previous_; // U[t - 1]
    int64_t              t_ = 0;
};

// Text token -> UTF-8, as Moshi's server prints it.
class Vocab {
public:
    explicit Vocab(std::vector<std::string> pieces) : pieces_(std::move(pieces)) {}
    size_t      size() const { return pieces_.size(); }
    std::string piece(int32_t id) const; // throws std::runtime_error for an id outside the vocabulary

private:
    std::vector<std::string> pieces_;
};

// Device tensors that outlive one graph: caches and histories, one slice per slot.
class StateBuffer {
public:
    explicit StateBuffer(size_t max_tensors);
    ~StateBuffer();
    StateBuffer(const StateBuffer &) = delete;
    StateBuffer & operator=(const StateBuffer &) = delete;

    ggml_context * ctx() const { return ctx_; }
    // allocates every tensor of ctx() on `device`, zeroed; `what` names it in errors
    void   allocate(ggml_backend_dev_t device, const std::string & what);
    size_t bytes() const;

private:
    ggml_context *        ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
};

// K and V of every layer of one transformer: [head_dim, heads, capacity, slots] each.
// A step writes position `offset` at offset % capacity and attends to every slot
// written so far; keys get RoPE before they are stored, so the ring's order does not
// matter.
struct KvCache {
    std::vector<ggml_tensor *> k, v;
    int heads    = 0;
    int capacity = 0;

    static KvCache create(ggml_context * ctx, int layers, int64_t dim, int heads, int capacity, int slots);
};

// One query against the cache of `layer` in `slot`, after storing its key and value.
// qkv is [3 dim]; rope_pos is an I32 [1] position, or nullptr for no RoPE; mask, when
// given, is added to the scores ([capacity]). Returns [dim].
ggml_tensor * attention(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * qkv, const KvCache & cache,
                        size_t layer, int slot, int64_t offset, ggml_tensor * rope_pos, ggml_tensor * mask);

// Collects the host data of a graph's inputs, set once the graph is allocated.
class GraphInputs {
public:
    ggml_tensor * i32(ggml_context * ctx, int32_t value);
    ggml_tensor * f32(ggml_context * ctx, std::vector<float> values);
    void          upload();

private:
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> i32_;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>>   f32_;
};

// The Temporal Transformer and the DepFormer, with the K/V of every slot on the device.
class Lm {
public:
    Lm(const Shared & s, GraphRunner & gr, int max_slots);

    // One step of `slot` at `position`: the n_inputs() tokens -> G (text + dep_q codes).
    std::vector<int32_t> step(int slot, int64_t position, const std::vector<int32_t> & tokens);

private:
    ggml_tensor * transformer(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x, const std::vector<LayerWeights> & layers,
                              const KvCache & cache, int slot, int64_t offset, ggml_tensor * rope_pos) const;
    // Temporal Transformer + text head: the normalized hidden state and the text token
    int32_t temporal(int slot, int64_t position, const std::vector<int32_t> & tokens, std::vector<float> & hidden);
    // DepFormer: dep_q codes, each conditioned on the token before it
    std::vector<int32_t> depformer(const std::vector<float> & hidden, int32_t text);

    const Shared & s_;
    GraphRunner &  gr_;
    int            max_slots_;
    StateBuffer    state_;
    KvCache        main_;  // per slot
    KvCache        depth_; // one slot: restarts at position 0 every frame
};

// One direction of Mimi, with the attention cache and the conv histories of every slot.
class MimiCodec {
public:
    enum class Side { Encoder, Decoder };

    MimiCodec(const Shared & s, GraphRunner & gr, Side side, int max_slots);

    void reset_slot(int slot);
    // Encoder: frame_samples samples -> n_q codes
    std::vector<int32_t> encode(int slot, const float * pcm);
    // Decoder: n_q codes -> frame_samples samples
    void decode(int slot, const std::vector<int32_t> & codes, float * pcm);

private:
    // graph building, for one slot (or, while declaring, for none)
    ggml_tensor * w(const std::string & name) const { return s_.mimi.get(name); }
    ggml_tensor * memory(const std::string & key, int64_t channels, int64_t length);
    ggml_tensor * conv(ggml_tensor * x, const std::string & name, int stride = 1);
    ggml_tensor * overlap(ggml_tensor * x, const std::string & name, int stride, int64_t channels);
    ggml_tensor * residual(ggml_tensor * x, const std::string & name);
    ggml_tensor * transform(ggml_tensor * x);
    ggml_tensor * build_encode();                                   // -> the PCM input; codes_ gets the codes
    ggml_tensor * build_decode(const std::vector<int32_t> & codes); // -> the PCM output
    void          begin(int slot);

    struct History {
        int64_t       channels = 0, length = 0;
        ggml_tensor * t        = nullptr; // [channels, length, slots]
    };

    const Shared &                           s_;
    GraphRunner &                            gr_;
    Side                                     side_;
    int                                      max_slots_;
    StateBuffer                              state_;
    KvCache                                  kv_;
    std::unordered_map<std::string, History> history_;
    std::vector<int64_t>                     pos_; // 25 Hz steps run, per slot

    // the graph being built
    bool                       declaring_ = false; // only collect the histories' shapes
    ggml_context *             ctx_       = nullptr;
    ggml_cgraph *              gf_        = nullptr;
    int                        slot_      = 0;
    int64_t                    pos0_      = 0; // the slot's 25 Hz steps before this frame
    GraphInputs                inputs_;
    std::vector<ggml_tensor *> codes_;
};

} // namespace moshi_s2s_streaming
} // namespace vwedjat
