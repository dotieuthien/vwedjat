// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.

#pragma once

// ZeroTTS internals, shared by the files of this folder:
//   zerotts_tts_streaming.cpp  hparams, weights, pipeline, stage runners
//   vi_normalizer.cpp   written Vietnamese (numbers, dates, acronyms) -> the words a speaker says
//   chunking.cpp        text -> segments of at most about 15 s of speech
//   tokenizer.cpp       a segment -> BPE ids
//   text_encoder.cpp    the tokens of a segment -> their states
//   global_decoder.cpp  the voice, <soa> and the frames of a segment -> a hidden state per frame
//   depth_decoder.cpp   a hidden state -> the channels of its frame
//   backbone.cpp        the three networks together, one segment per slot, and their weights
// The codec that turns the frames into PCM is layers/codec/moss; UTF-8, NFC and the
// character classes chunking and the tokenizer are written with are layers/tokenizer/unicode.

#include <vwedjat/model_runner.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/codec/moss.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstddef>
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
    uint32_t max_frames = 375;  // of one segment: 30 s at 12.5 frames a second, twice what
                                // split_segments() lets a segment's text be
    uint32_t max_text   = 512;  // tokens of one segment

    // decoder positions of one segment: the voice, <soa>, the frames
    uint32_t n_ctx() const { return n_voice_queries + 1 + max_frames; }
};

constexpr const char * kName = "zerotts-tts-streaming";

// ids the weights were trained with (the control head is the text embedding)
constexpr int32_t kBos = 1, kEot = 2, kSoa = 3, kSlot = 4, kEoa = 5;

struct Norm { ggml_tensor * w = nullptr, * b = nullptr; };
struct Attn { ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr; };
struct Ffn  { ggml_tensor * up_w = nullptr, * up_b = nullptr, * down_w = nullptr, * down_b = nullptr; };

struct TextLayer  { Norm norm_attn, norm_ffn; Attn attn; Ffn ffn; };
struct DecLayer   { Norm norm_self, norm_cross, norm_context, norm_ffn; Attn self, cross; Ffn ffn; };
struct LocalLayer { Norm norm_attn, norm_ffn; Attn attn; Ffn ffn; };

// The weights of the three networks: they share the embeddings.
struct BackboneWeights {
    ggml_tensor * text_embed = nullptr; // also the control head (tied)
    Norm          text_ln_f, ln_f, local_ln_f;
    ggml_tensor * depth_embed = nullptr; // {d_model, n_depth}
    std::vector<TextLayer>     txt;
    std::vector<DecLayer>      dec;
    std::vector<LocalLayer>    loc;
    std::vector<ggml_tensor *> audio_embed, audio_head; // per codebook

    static BackboneWeights declare(ModelLoader & ml, const Params & p);
};

class Tokenizer;
class ViNormalizer;

// A voice: n_voice_queries latents of d_model floats, all the model knows of a speaker.
struct Voice {
    std::string        name;
    std::vector<float> latents;
};

struct Shared {
    Params             p;
    BackboneWeights    backbone;
    std::vector<Voice> voices;           // voices[0] is the default
    std::shared_ptr<const Tokenizer> tokenizer; // the checkpoint's; shared by the threads, it has no state
    std::shared_ptr<const ViNormalizer> normalizer; // not the checkpoint's: the build's acronyms; no state either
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

// Graph keys of the tts_engine stage's GraphRunner, which the three networks share; the
// depth decoder's graphs, one per depth and width, are from kLocalGraph on.
enum : uint64_t { kTextGraph = 1, kVoiceGraph, kVoiceCopyGraph, kStepGraph, kLocalGraph };

// What the layers of the three networks are built from (backbone.cpp).
// A copy into a cache is a root of the graph, added before the nodes that read the cache:
// ggml computes the nodes in the order they were added.
void          add_root(GraphRunner & gr, ggml_cgraph *& gf, ggml_tensor * t);
ggml_tensor * layer_norm(ggml_context * c, ggml_tensor * x, const Norm & n, float eps);
ggml_tensor * feed_forward(ggml_context * c, ggml_tensor * x, const Ffn & f); // Linear, SiLU, Linear
ggml_tensor * rope(ggml_context * c, ggml_tensor * x, ggml_tensor * pos, int d_head, float theta);
void          set_i32(ggml_tensor * t, const std::vector<int32_t> & v);

// The text encoder: bidirectional, over the tokens of one segment. It keeps nothing
// between segments, so it is graph code only.
class TextEncoder {
public:
    explicit TextEncoder(const Shared & s) : s_(s) {}

    // Adds the encoder to a graph. `ids` and `pos` hold the tokens of several segments, one
    // segment after the other, `lengths[i]` of segment i; `pos` is a token's place in its
    // own segment. Returns their states, (d_model, tokens): the products with the weights
    // take every token at once, and a segment attends to its own tokens.
    ggml_tensor * build(ggml_context * c, ggml_tensor * ids, ggml_tensor * pos, const std::vector<int> & lengths) const;

private:
    const Shared & s_;
};

// The global decoder: causal, over the positions [voice | <soa> | frames] of a segment,
// with cross-attention to the segment's text. A slot holds the caches of one segment and
// the hidden state of its last position, which predicts the next frame.
class GlobalDecoder {
public:
    // One slot's part of advance(): the frame it feeds back.
    struct StepItem {
        int             slot;
        const int32_t * codes;
    };

    // One slot's part of voices(): latents (n_voice_queries * d_model floats, query by
    // query), or a voice of the checkpoint (Shared::voices) by its index.
    struct VoiceItem {
        int           slot;
        const float * latents; // null with `preset`
        int           preset;  // -1 with `latents`
    };

    // gr: the stage's graph runner, which outlives the decoder.
    GlobalDecoder(const Shared & s, GraphRunner & gr, int max_slots);
    ~GlobalDecoder();
    GlobalDecoder(const GlobalDecoder &) = delete;
    GlobalDecoder & operator=(const GlobalDecoder &) = delete;

    // what the caches of one slot take on the device once a segment has begun in it
    static size_t slot_bytes(const Params & p);

    // A segment starts in the slot: no position written. Its caches are allocated the
    // first time.
    void reset(int slot);

    // Adds to a graph the text of several segments, projected once into every layer's
    // cross-attention keys and values and copied into the slots' caches: they do not change
    // within a segment. `states` and `pos` as TextEncoder::build() returns and takes them;
    // segment i is `lengths[i]` tokens and goes to `slots[i]`.
    void cache_text(ggml_context * c, ggml_cgraph *& gf, ggml_tensor * states, ggml_tensor * pos, const std::vector<int> & slots,
                    const std::vector<int> & lengths);

    // The voice positions of several slots. The voice latents attend to each other and to
    // nothing of the request, so what a voice of the checkpoint leaves in a slot's caches
    // is computed the first time it is used and copied after.
    void voices(const std::vector<VoiceItem> & items);

    // <soa> in several slots, in one step: the first position that sees the text. Its
    // hidden state predicts frame 0.
    void soa(const std::vector<int> & slots);

    // Feeds a frame back in each of several different slots, in one step: the hidden state
    // then predicts the next one. Throws std::runtime_error past max_frames.
    void advance(const std::vector<StepItem> & items);

    bool                       begun(int slot) const;    // <soa> has run since reset()
    int                        n_frames(int slot) const; // frames fed back since <soa>
    const std::vector<float> & hidden(int slot) const;   // d_model floats

private:
    struct Slot {
        ggml_context *             ctx = nullptr;
        ggml_backend_buffer_t      buf = nullptr;
        std::vector<ggml_tensor *> kv_k, kv_v; // self-attention, per layer
        std::vector<ggml_tensor *> cx_k, cx_v; // cross-attention to the text, per layer
        int                        n_kv   = 0; // positions written
        int                        n_text = 0;
        std::vector<float>         h;
    };
    // The keys and values of a checkpoint voice's positions, per layer
    struct VoiceCache {
        ggml_context *             ctx = nullptr;
        ggml_backend_buffer_t      buf = nullptr;
        std::vector<ggml_tensor *> k, v;
    };

    void   check_slot(int slot) const;
    Slot & slot_state(int slot); // allocates its caches the first time
    void   run_voice(Slot & st, const float * voice);
    // the voice positions between slots' caches and the voices' own: `save` from the slot, else to it
    void   copy_voices(const std::vector<Slot *> & slots, const std::vector<int> & presets, bool save);
    void   run_steps(const std::vector<Slot *> & slots, const std::vector<const int32_t *> & codes); // null codes: <soa>

    const Shared &          s_;
    GraphRunner &           gr_;
    std::vector<Slot>       slots_;
    std::vector<VoiceCache> voices_; // of the checkpoint's voices, those that have been used
};

// The depth decoder: draws the channels of one frame, the control channel and then the
// codebooks, from the global decoder's hidden state. Its cache is only that frame's.
class DepthDecoder {
public:
    // One slot's part of frames(): its draws, and `eoa`, whether the control channel drew <eoa>.
    struct FrameItem {
        int             slot;
        bool            forbid_eoa;
        float           ctrl_u;
        const float *   audio_u; // num_codebooks draws in [0, 1)
        int32_t *       codes;   // num_codebooks codes, written
        const int32_t * forced = nullptr;
        bool            eoa    = false;
    };

    // gr: the stage's graph runner, which outlives the decoder. max_batch: the most slots
    // one frames() takes.
    DepthDecoder(const Shared & s, GraphRunner & gr, int max_slots, int max_batch);
    ~DepthDecoder();
    DepthDecoder(const DepthDecoder &) = delete;
    DepthDecoder & operator=(const DepthDecoder &) = delete;

    // A segment starts in the slot: no code drawn in it yet (the repetition penalty is
    // over the codes of a segment).
    void reset(int slot);

    // A frame of 1 to max_batch different slots in one pass: the weights are read once for
    // all of them. `hidden[i]`: the global decoder's hidden state of items[i].slot.
    void frames(std::vector<FrameItem> & items, const std::vector<const float *> & hidden, const Sampling & sampling);

private:
    // One depth at one width: its graph is built once and computed again.
    struct Step {
        uint64_t      generation = 0;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * in_h = nullptr, * in_id = nullptr, * in_ctrl_ids = nullptr, * logits = nullptr;
    };

    void step(int depth, size_t width_index, const float * hidden, const int32_t * ids, float * logits);

    const Shared &                    s_;
    GraphRunner &                     gr_;
    ggml_context *                    ctx_ = nullptr;
    ggml_backend_buffer_t             buf_ = nullptr;
    std::vector<ggml_tensor *>        kv_k_, kv_v_; // per layer: one frame of max_batch requests
    std::vector<int>                  widths_;      // requests a graph takes: 1, 2, 4, ..., max_batch
    std::vector<Step>                 steps_;       // per width and depth
    std::vector<float>                logits_;
    std::vector<std::vector<uint8_t>> seen_;        // per slot, the codes drawn in its segment: num_codebooks * codebook_size
};

// The backbone, the three networks together, one segment per slot:
//
//     backbone.begin(slot, ids, voice);
//     for (t = 0;; ++t) {
//         eoa = backbone.frame(slot, forbid_eoa, sampling, u_ctrl, u_audio, codes);
//         ... keep the frame, or stop ...
//         backbone.advance(slot, codes);
//     }
//
// frames() decodes a frame of several slots at once. The random draws are arguments, so
// that a run can be repeated and compared.
class Backbone {
public:
    using FrameItem = DepthDecoder::FrameItem;
    using StepItem  = GlobalDecoder::StepItem;

    // gr: the stage's graph runner, which outlives the backbone and runs no other graphs
    // (the networks key their own). max_batch: the most slots one frames() takes.
    Backbone(const Shared & s, GraphRunner & gr, int max_slots, int max_batch = 1);

    // what the caches of one slot take on the device once a segment has begun in it
    static size_t slot_bytes(const Params & p);

    // Starts a segment: encodes `text_ids` (<bos> ... <eot>), runs the voice latents
    // (n_voice_queries * d_model floats, query by query) and <soa>, and leaves the hidden
    // state that predicts frame 0. Throws std::runtime_error for a text longer than max_text.
    void begin(int slot, const std::vector<int32_t> & text_ids, const float * voice);

    // The same for the segments of several slots, each slot once: their texts go through
    // the text encoder together and their <soa> through the global decoder together.
    // Starting a segment costs more than its tokens, and the segments share it.
    // The voice is latents, as above, or a voice of the checkpoint (Shared::voices) by its
    // index.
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

    // frame() for 1 to max_batch different slots in one pass of the depth decoder
    void frames(std::vector<FrameItem> & items, const Sampling & sampling);

    // advance() for different slots in one step of the global decoder
    void advance(const std::vector<StepItem> & items);

    // Feeds the frame back: the hidden state then predicts the next one. Throws
    // std::runtime_error past max_frames.
    void advance(int slot, const int32_t * codes);

    int                        n_frames(int slot) const { return global_decoder_.n_frames(slot); } // frames fed back since begin()
    const std::vector<float> & hidden(int slot) const { return global_decoder_.hidden(slot); }     // d_model floats

private:
    // the text encoder and the cross-attention caches of segments [first, last), in one graph
    void run_text(const std::vector<Segment> & segments, size_t first, size_t last);

    const Shared & s_;
    GraphRunner &  gr_;
    TextEncoder    text_encoder_;
    GlobalDecoder  global_decoder_;
    DepthDecoder   depth_decoder_;
};

// Written Vietnamese -> the words a speaker says: dates, clock times, numbers, acronyms
// (vi_normalizer.cpp). The model was not trained to voice the written forms.
class ViNormalizer {
public:
    ViNormalizer(); // with the acronyms this build has (vi_abbreviations.txt)
    // abbreviations: "ACRONYM:reading[,reading...]" a line, UTF-8; the first reading is spoken
    explicit ViNormalizer(const std::string & abbreviations);
    ~ViNormalizer();

    // UTF-8 text in, UTF-8 text out, in Unicode NFC. Text without such forms comes back
    // as it is, but for NFC; URLs and e-mail addresses are never touched.
    std::string normalize(const std::string & text) const;

private:
    struct Readings;
    std::unique_ptr<Readings> readings_;
};

// The segments of a text, each at most about 15 s of speech and with the punctuation of
// one utterance: the model is trained on utterances, so a long text is cut at its
// punctuation (chunking.cpp). A wrong id does not fail, it makes the model speak worse:
// this and the tokenizer give what the training code gives, code point for code point, on
// every Unicode text.
std::vector<std::string> split_segments(const std::string & text);

// A segment -> BPE ids, with the checkpoint's tokenizer (tokenizer.cpp).
class Tokenizer {
public:
    // tokenizer_json: the checkpoint's tokenizer.json (Hugging Face tokenizers). Throws
    // std::runtime_error for a tokenizer this code does not implement.
    explicit Tokenizer(const std::string & tokenizer_json);
    ~Tokenizer();

    // the ids of every segment of `text` (split_segments), one after the other, each <bos> ... <eot>
    std::vector<int32_t> tokenize(const std::string & text) const;

    std::vector<int32_t> encode(const std::string & segment) const; // BPE ids, without <bos> and <eot>
    static std::string   nfc(const std::string & text);             // UTF-8 text in Unicode NFC, the first step of encode()

private:
    struct Bpe;
    std::unique_ptr<Bpe> bpe_;
};

} // namespace zerotts_tts_streaming
} // namespace vwedjat
