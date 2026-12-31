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
//   sampling.cpp             top-k sampling as graph ops

#pragma once

#include <vwedjat/model_runner.hpp>

#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vwedjat {

class GraphRunner;
class Model;

namespace moshi_s2s_streaming {

// The Mimi codec of mimi.version 1 (24 kHz, 12.5 Hz frames, 8 codebooks of 2048 codes).
// Neither checkpoint stores Mimi hparams: the version fixes them, and load() checks every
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

// The language model, as the moshi.* keys of the GGUF or kyutai's config.json give it.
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
    // Kyutai's checkpoint packs the attention of every DepFormer step into one matrix
    // per layer: this step's rows of in_proj and out_proj start here (0 when unpacked).
    int64_t       in_row   = 0;
    int64_t       out_row  = 0;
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

    // the GGUF's tensors, or kyutai's (norms as F32, the DepFormer's packed attention)
    static LmWeights declare(ModelLoader & ml, const Params & p);
};

// Mimi's tensors by the names the graph code uses (the GGUF's, without "mimi."), all F32.
// From kyutai's checkpoint, the convolutions are laid out as the GGUF's and the codebooks
// and their squared norms computed, as the converter does.
struct MimiWeights {
    std::unordered_map<std::string, ggml_tensor *> tensors;

    ggml_tensor * get(const std::string & name) const; // std::logic_error when not declared

    static MimiWeights declare(ModelLoader & ml);
};

// How the LM picks its tokens: Moshi's own defaults (LMGen in moshi/models/lm.py).
// Run greedy, Moshi greets and then rarely speaks, whatever the user says.
struct Sampling {
    bool  greedy      = false; // the most likely token: only to compare with a reference run greedy
    float temp_text   = 0.7f;
    int   top_k_text  = 25;
    float temp_audio  = 0.8f;
    int   top_k_audio = 250;
};

// One token from n logits: the first maximum when rng is null, top_k < 2 or temp <= 0;
// else a draw from the top_k most likely at temperature temp.
int32_t pick_token(const float * logits, int n, float temp, int top_k, std::mt19937_64 * rng);

// pick_token as graph ops: F32 logits [vocab, batch] -> I32 IDs [batch]. Pass F32 draws
// [1, batch] in [0, 1) for a draw, or nullptr for greedy decoding.
ggml_tensor * sample_token(ggml_context * ctx, ggml_tensor * logits, ggml_tensor * uniform,
                           float temperature, int top_k);

// Sets how a loaded moshi-s2s-streaming model picks its tokens, for the stage runners it
// creates afterwards. Throws std::invalid_argument for another model.
void set_sampling(Model & model, const Sampling & sampling);

struct Shared {
    Params                   p;
    Sampling                 sampling;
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

// Batch columns can change order between graphs. Only slot indexes persistent state.
struct Row {
    int slot;
    int64_t position;
};

// Collects the host data of a graph's inputs, set once the graph is allocated.
class GraphInputs {
public:
    ggml_tensor * i32(ggml_context * ctx, std::vector<int32_t> values);
    ggml_tensor * f32(ggml_context * ctx, std::vector<float> values);
    void          upload();

private:
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> i32_;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>>   f32_;
};

// Cache addressing and padding are shared by all layers of one step.
struct AttentionBatch {
    int64_t length = 0;
    int first_slot = 0;
    ggml_tensor * writes = nullptr;
    ggml_tensor * reads = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * rope_pos = nullptr;

    AttentionBatch(ggml_context * ctx, GraphInputs & in, const KvCache & cache, const std::vector<Row> & rows,
                   bool rope, bool first_of_pair = false);
};

ggml_tensor * attention(ggml_context * ctx, ggml_tensor * qkv, const KvCache & cache,
                        size_t layer, const AttentionBatch & batch);

// The Temporal Transformer and the DepFormer, with the K/V of every slot on the device.
class Lm {
public:
    Lm(const Shared & s, GraphRunner & gr, int max_slots);

    struct Input {
        Row row;
        std::vector<int32_t> tokens;
        std::mt19937_64 * rng;
    };
    // One graph covers the Temporal step and all codebooks for every row.
    std::vector<std::vector<int32_t>> step_batch(const std::vector<Input> & batch);

    // One step of `slot` at `position`: the n_inputs() tokens -> G (text + dep_q codes),
    // drawn with `rng` unless the sampling is greedy.
    std::vector<int32_t> step(int slot, int64_t position, const std::vector<int32_t> & tokens, std::mt19937_64 & rng);

private:
    ggml_tensor * transformer(ggml_context * ctx, ggml_tensor * x, const std::vector<LayerWeights> & layers,
                              const KvCache & cache, const AttentionBatch & batch) const;

    const Shared & s_;
    const Sampling sampling_; // as it was when the runner was made
    GraphRunner &  gr_;
    int            max_slots_;
    StateBuffer    state_;
    KvCache        main_;  // per slot
    KvCache        depth_; // per batch row: restarts at position 0 every frame
};

// One direction of Mimi, with the attention cache and the conv histories of every slot.
class MimiCodec {
public:
    enum class Side { Encoder, Decoder };

    MimiCodec(const Shared & s, GraphRunner & gr, Side side, int max_slots);

    void reset_slot(int slot);
    // Contiguous frames in slot-list order, frame_samples samples -> n_q codes each.
    std::vector<int32_t> encode(const std::vector<int> & slots, const float * pcm);
    // Contiguous frames in slot-list order, n_q codes -> frame_samples samples each.
    void decode(const std::vector<int> & slots, const std::vector<int32_t> & codes, float * pcm);

private:
    // graph building, for a batch (or, while declaring, for none)
    ggml_tensor * w(const std::string & name) const { return s_.mimi.get(name); }
    ggml_tensor * memory(const std::string & key, int64_t channels, int64_t length);
    ggml_tensor * conv(ggml_tensor * x, const std::string & name, int stride = 1);
    ggml_tensor * overlap(ggml_tensor * x, const std::string & name, int stride, int64_t channels);
    ggml_tensor * residual(ggml_tensor * x, const std::string & name);
    ggml_tensor * transform(ggml_tensor * x);
    ggml_tensor * build_encode();                                   // -> the PCM input; codes_ gets the codes
    ggml_tensor * build_decode(const std::vector<int32_t> & codes); // -> the PCM output
    void          begin(const std::vector<int> & slots);
    void          finish_graph(); // gf_ from order_
    void          save(const std::string & key, ggml_tensor * x, int64_t start);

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
    std::vector<ggml_tensor *> order_; // the graph's outputs and cache writes, in build order
    std::vector<int>           slots_;
    int64_t                    batch_ = 1;
    GraphInputs                inputs_;
    std::vector<ggml_tensor *> codes_;
};

// hparams of either checkpoint; std::runtime_error for a variant this code does not implement
Params load_params(const ModelLoader & ml);

// The text vocabulary: tokenizer.ggml.tokens of the GGUF, or the pieces of the SentencePiece
// model kyutai's config.json names (tokenizer_name), by id.
std::vector<std::string> load_pieces(const ModelLoader & ml);

// The pieces of a SentencePiece model file (a ModelProto), by id; std::runtime_error when
// it is not one.
std::vector<std::string> read_sentencepiece_pieces(const std::string & path);

} // namespace moshi_s2s_streaming
} // namespace vwedjat
