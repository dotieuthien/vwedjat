// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.

#pragma once

// ZeroTTS internals, shared by the files of this folder:
//   zerotts_tts_streaming.cpp  hparams, weights, pipeline, stage runners
//   frontend.cpp  text -> segments -> BPE ids
//   engine.cpp    text encoder, global decoder, depth decoder: one frame of codes per step
// The codec that turns the frames into PCM is layers/codec/moss.

#include <vwedjat/model_runner.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/codec/moss.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

class Weights;

namespace zerotts_tts_streaming {

struct Params {
    // text encoder and global decoder: the same width and depth
    uint32_t d_model = 0, n_heads = 0, n_layers = 0, d_ff = 0;
    // depth decoder: the channels of one frame, the control channel first
    uint32_t local_n_layers = 0, local_n_heads = 0, local_d_ff = 0, n_depth = 0;
    uint32_t num_codebooks = 0, codebook_size = 0, vocab_size = 0;
    uint32_t n_voice_queries = 0; // latents of a voice, the first positions of the decoder
    bool     cross_qk_norm   = false;
    float    rope_theta = 0, layer_norm_eps = 0, qk_norm_eps = 0;

    // Not in the checkpoint: the sizes the caches are allocated for.
    uint32_t max_frames = 375;  // of one segment: 30 s at 12.5 frames a second, twice what the
                                // front end lets a segment's text be
    uint32_t max_text   = 512;  // tokens of one segment

    // decoder positions of one segment: the voice, <soa>, the frames
    uint32_t n_ctx() const { return n_voice_queries + 1 + max_frames; }
};

// ids the weights were trained with (the control head is the text embedding)
constexpr int32_t kBos = 1, kEot = 2, kSoa = 3, kSlot = 4, kEoa = 5;

struct Norm { ggml_tensor * w = nullptr, * b = nullptr; };
struct Attn { ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr; };
struct Ffn  { ggml_tensor * up_w = nullptr, * up_b = nullptr, * down_w = nullptr, * down_b = nullptr; };

struct TextLayer  { Norm norm_attn, norm_ffn; Attn attn; Ffn ffn; };
struct DecLayer   { Norm norm_self, norm_cross, norm_context, norm_ffn; Attn self, cross; Ffn ffn; };
struct LocalLayer { Norm norm_attn, norm_ffn; Attn attn; Ffn ffn; };

struct EngineWeights {
    ggml_tensor * text_embed = nullptr; // also the control head (tied)
    Norm          text_ln_f, ln_f, local_ln_f;
    ggml_tensor * depth_embed = nullptr; // {d_model, n_depth}
    std::vector<TextLayer>     txt;
    std::vector<DecLayer>      dec;
    std::vector<LocalLayer>    loc;
    std::vector<ggml_tensor *> audio_embed, audio_head; // per codebook

    static EngineWeights declare(ModelLoader & ml, const Params & p);
};

class Frontend;

// A voice: n_voice_queries latents of d_model floats, all the model knows of a speaker.
struct Voice {
    std::string        name;
    std::vector<float> latents;
};

struct Shared {
    Params             p;
    EngineWeights      engine;
    std::vector<Voice> voices;           // voices[0] is the default
    std::shared_ptr<const Frontend> frontend; // the checkpoint's tokenizer; shared by the threads, it has no state
    std::vector<int32_t> silence_frame;  // the codes the codec decodes to silence
    bool                      has_codec = false; // false: the backbone only
    layers::MossCodecParams   codec;
    layers::MossCodecWeights  codec_weights;
    ggml_backend_dev_t device = nullptr; // null: loaded without weights
};

// The draws of a request, from its seed (mulberry32): a seed gives the same frames on
// every platform.
struct Rng {
    uint32_t state;
    float next() {
        state += 0x6d2b79f5u;
        uint32_t t = state;
        t = (t ^ (t >> 15)) * (t | 1u);
        t ^= t + (t ^ (t >> 7)) * (t | 61u);
        return float(double(t ^ (t >> 14)) / 4294967296.0);
    }
};

// The hparams of `ml` (zerotts_tts_streaming.cpp).
Params load_params(const ModelLoader & ml);

// What a stage takes on the device at its limits: the caches of its slots, when every
// slot has run, and what the requests of a full batch take while it runs.
struct StageMemory {
    std::string stage;
    int         slots = 0, batch = 0; // max_slots, max_batch_size
    size_t      slot_bytes = 0;       // a slot's caches
    size_t      batch_bytes = 0;      // a request of a batch, beside its caches

    size_t bytes() const { return size_t(slots) * slot_bytes + size_t(std::min(slots, batch)) * batch_bytes; }
};
// Throws std::runtime_error when the stages together take more than `free_bytes` of
// `device`: a slot's caches are allocated when a request first runs in it, and a request
// that finds none fails with the others of its round, at the load the limits were set for.
// The message gives the largest max_slots, the same for every stage, that fits.
void check_stages_fit(const std::vector<StageMemory> & stages, size_t free_bytes, const std::string & device);

// The hparams of `ml` and, with a device, its weights, tokenizer and voices onto it. Throws
// std::runtime_error for a checkpoint that holds the backbone only.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

struct Sampling {
    float   text_temperature         = 1.0f; // control channel: <slot> or <eoa>
    int32_t text_topk                = 50;
    float   audio_temperature        = 0.8f;
    int32_t audio_topk               = 25;
    float   audio_topp               = 0.95f;
    float   audio_repetition_penalty = 1.2f;
};

// The backbone, one segment per slot:
//
//     engine.begin(slot, ids, voice);
//     for (t = 0;; ++t) {
//         eoa = engine.frame(slot, forbid_eoa, sampling, u_ctrl, u_audio, codes);
//         ... keep the frame, or stop ...
//         engine.advance(slot, codes);
//     }
//
// frames() decodes a frame of several slots at once. The random draws are arguments, so
// that a run can be repeated and compared.
class Engine {
public:
    // One slot's part of frames(): what frame() takes, and `eoa`, what it returns.
    struct FrameItem {
        int             slot;
        bool            forbid_eoa;
        float           ctrl_u;
        const float *   audio_u;
        int32_t *       codes;
        const int32_t * forced = nullptr;
        bool            eoa    = false;
    };

    // One slot's part of advance(): the frame it feeds back.
    struct StepItem {
        int             slot;
        const int32_t * codes;
    };

    // gr: the stage's graph runner, which outlives the engine and runs no other graphs
    // (the engine keys its own). max_batch: the most slots one frames() takes.
    Engine(const Shared & s, GraphRunner & gr, int max_slots, int max_batch = 1);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    // what the caches of one slot take on the device once a segment has begun in it
    static size_t slot_bytes(const Params & p);

    // Starts a segment: encodes `text_ids` (<bos> ... <eot>), runs the voice latents
    // (n_voice_queries * d_model floats, query by query) and <soa>, and leaves the hidden
    // state that predicts frame 0. Throws std::runtime_error for a text longer than max_text.
    void begin(int slot, const std::vector<int32_t> & text_ids, const float * voice);

    // The same for the segments of several slots, each slot once: their texts go through
    // the text encoder together and their <soa> through the decoder together. Starting a
    // segment costs more than its tokens, and the segments share it.
    // The voice is latents, as above, or a voice of the checkpoint (Shared::voices) by its
    // index: the voice latents attend to each other and to nothing of the request, so
    // what they leave in a slot's caches is computed the first time the voice is used and
    // copied after.
    struct Segment {
        int                          slot;
        const std::vector<int32_t> * text_ids;
        const float *                voice;       // null with `preset`
        int                          preset = -1; // a voice of the checkpoint
    };
    void begin(const std::vector<Segment> & segments);

    // One frame from the slot's hidden state: the control channel, then num_codebooks
    // codes into `codes`. `audio_u`: num_codebooks draws in [0, 1). Returns whether the
    // control channel drew <eoa>. With `forced`, each codebook is given these codes of the
    // codebooks before it instead of its own draws, and `codes` still reports the draws:
    // two sets of weights, or two devices, that draw one code differently then go on
    // from the same frame, so their draws can be compared one by one.
    bool frame(int slot, bool forbid_eoa, const Sampling & sampling, float ctrl_u, const float * audio_u, int32_t * codes,
               const int32_t * forced = nullptr);

    // frame() for 1 to max_batch different slots in one pass of the depth decoder: its
    // weights are read once for all of them.
    void frames(std::vector<FrameItem> & items, const Sampling & sampling);

    // advance() for different slots in one step of the global decoder
    void advance(const std::vector<StepItem> & items);

    // Feeds the frame back: the hidden state then predicts the next one. Throws
    // std::runtime_error past max_frames.
    void advance(int slot, const int32_t * codes);

    int                        n_frames(int slot) const; // frames fed back since begin()
    const std::vector<float> & hidden(int slot) const;   // d_model floats

private:
    struct Slot {
        ggml_context *             ctx = nullptr;
        ggml_backend_buffer_t      buf = nullptr;
        std::vector<ggml_tensor *> kv_k, kv_v; // decoder self-attention, per layer
        std::vector<ggml_tensor *> cx_k, cx_v; // cross-attention to the text, per layer
        int                        n_kv   = 0; // decoder positions written
        int                        n_text = 0;
        std::vector<float>         h;
        std::vector<uint8_t>       seen;       // codes drawn in this segment: num_codebooks * codebook_size
    };
    // One depth of the depth decoder at one width: its graph is built once and computed again.
    struct LocalStep {
        uint64_t      generation = 0;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * in_h = nullptr, * in_id = nullptr, * in_ctrl_ids = nullptr, * logits = nullptr;
    };

    // The decoder's keys and values of a checkpoint voice's positions, per layer
    struct VoiceCache {
        ggml_context *             ctx = nullptr;
        ggml_backend_buffer_t      buf = nullptr;
        std::vector<ggml_tensor *> k, v;
    };

    Slot & slot_state(int slot); // allocates its caches the first time
    // the voice positions between slots' caches and the voices' own: `save` from the slot, else to it
    void   copy_voices(const std::vector<Slot *> & slots, const std::vector<int> & presets, bool save);
    void   run_text(const std::vector<Slot *> & slots, const std::vector<const std::vector<int32_t> *> & ids);
    void   run_voice(Slot & st, const float * voice);
    void   run_steps(const std::vector<Slot *> & slots, const std::vector<const int32_t *> & codes); // null codes: <soa>
    void   local_step(int depth, size_t width_index, const float * hidden, const int32_t * ids, float * logits);

    const Shared &             s_;
    GraphRunner &              gr_;
    std::vector<Slot>          slots_;
    std::vector<VoiceCache>    voices_;        // of the checkpoint's voices, those that have been used
    ggml_context *             local_ctx_ = nullptr;
    ggml_backend_buffer_t      local_buf_ = nullptr;
    std::vector<ggml_tensor *> lkv_k_, lkv_v_; // depth decoder, per layer: one frame of max_batch requests
    std::vector<int>           widths_;        // requests a depth decoder graph takes: 1, 2, 4, ..., max_batch
    std::vector<LocalStep>     local_;         // per width and depth
    std::vector<float>         logits_;
};

// Text -> BPE ids, segment after segment, each <bos> ... <eot>: the model is trained on
// utterances, so a long text is cut at its punctuation.
class Frontend {
public:
    // tokenizer_json: the checkpoint's tokenizer.json (Hugging Face tokenizers). Throws
    // std::runtime_error for a tokenizer this code does not implement.
    explicit Frontend(const std::string & tokenizer_json);
    ~Frontend();

    // the ids of every segment of `text`, one after the other
    std::vector<int32_t> tokenize(const std::string & text) const;

    // The steps of tokenize():
    static std::string              nfc(const std::string & text);      // UTF-8 text in Unicode NFC
    static std::vector<std::string> segments(const std::string & text); // at most about 15 s of speech each
    std::vector<int32_t>            encode(const std::string & segment) const; // BPE ids, without <bos> and <eot>

private:
    struct Tokenizer;
    std::unique_ptr<Tokenizer> tok_;
};

} // namespace zerotts_tts_streaming
} // namespace vwedjat
