#pragma once

// NemotronLabs VoiceChat internals, shared by the files of this folder:
//   nemotronlabs_voicechat_s2s_streaming.cpp  hparams, checks, pipeline, stage runners and schedulers
// and a file per network, named for the stage that runs it:
//   thinker.cpp     the LLM: its weights (Mamba-2, MLP and attention blocks) and a position a step
//   talker.cpp      the speech generator: its weights (backbone, subword encoder, mixture head)
//                   and a frame of audio codes a step
//   code2wav.cpp    the audio codec's decoder: a frame of codes -> its samples
//   transcript.cpp  the user's words: the shared RNN-T decoder on the encoder's frames; no stage
//                   runs it yet
// The mel front end and the encoder of the `perception` stage, the RNNT that reads the user's
// words and the tokenizer are the shared ones (layers/).

#include "core/kv_cache.hpp"
#include "core/model_loader.hpp"
#include "layers/bpe_tokenizer.hpp"
#include "layers/fastconformer.hpp"
#include "layers/nemo_features.hpp"
#include "layers/rnnt.hpp"

#include <vwedjat/config.hpp>
#include <vwedjat/model_runner.hpp>
#include <vwedjat/scheduler.hpp>

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat {
namespace nemotronlabs_voicechat_s2s_streaming {

inline constexpr const char * kName = "nemotronlabs-voicechat-s2s-streaming";

// Every conversation draws its audio from this seed: the same user gets the same agent.
// TODO: a seed, a system prompt and tools per conversation, once request params reach the stages.
inline constexpr uint64_t kSeed = 299792458;

// What the speech generator's two attentions are written for. The published config leaves
// these to its libraries' defaults; load() refuses a config that says otherwise.
inline constexpr float kTtsRopeLocalBase   = 1e4f;   // rotary base of a backbone block,
inline constexpr float kTtsRopeGlobalBase  = 1e6f;   //   of every Params::tts_global_every-th
inline constexpr float kSubRopeBase        = 1e4f;   //   and of the subword encoder
inline constexpr float kTtsAttnScalarValue = 256.0f; // scores times its inverse square root, whatever the head size
inline constexpr float kTtsNormEpsValue    = 1e-6f;

// The codec's decoder: no key of the config.
inline constexpr float kCodecNormEps      = 1e-6f;  // of a block's norm over its channels
inline constexpr float kCodecMaxMagnitude = 100.0f; // a bin's magnitude stays under it

struct Params {
    layers::NemoFeaturesParams  mel;
    layers::FastConformerParams enc;
    layers::RnntParams          rnnt;

    // LLM: one block a layer, of the kind llm_pattern gives. The sizes no config.json key
    // gives are read from the tensors (0 and "" for a checkpoint without them).
    uint32_t    llm_embd      = 0;
    uint32_t    llm_layers    = 0;
    std::string llm_pattern;             // a character a layer: 'M' Mamba-2, '-' MLP, '*' attention, '?' none or several
    uint32_t    llm_vocab     = 0;
    uint32_t    mamba_heads   = 0;
    uint32_t    mamba_inner   = 0;       // heads * head size
    uint32_t    mamba_conv    = 0;       // kernel of the causal conv
    uint32_t    mamba_xbc     = 0;       // channels of the conv: inner + 2 * groups * state
    uint32_t    llm_ff        = 0;
    uint32_t    attn_q        = 0;       // query heads * attn_head_dim
    uint32_t    attn_kv       = 0;       // key / value heads * attn_head_dim
    uint32_t    mamba_groups  = 8;       // the base LLM's, which the checkpoint does not store
    uint32_t    attn_head_dim = 128;
    float       llm_norm_eps  = 1e-5f;
    // A position's input is the sum of three channels, each times its weight: the text token
    // before, the frame (or the prompt token in its place), the tool token before.
    float       text_weight = 1.0f, audio_weight = 1.0f, func_weight = 1.0f;
    std::string pad_token, bos_token, eos_token;
    // ids in the LLM's tokenizer, -1 until it is read with the weights
    int32_t     pad_id = -1, bos_id = -1, eos_id = -1;                   // text channel: nothing, the agent starts, it stops
    int32_t     call_start_id = -1, call_end_id = -1, response_end_id = -1; // tool channel

    // speech generator
    uint32_t    tts_embd        = 0;
    uint32_t    tts_layers      = 0;
    uint32_t    tts_heads       = 0;
    uint32_t    tts_head_dim    = 0;
    uint32_t    tts_ff          = 0;
    uint32_t    tts_window      = 0;     // positions the attention looks back
    uint32_t    tts_global_every = 6;    // every such block has the long rotary base
    uint32_t    sub_embd        = 0;     // subword encoder: a token's characters -> one embedding
    uint32_t    sub_heads       = 0;
    uint32_t    sub_head_dim    = 0;
    uint32_t    sub_ff          = 0;
    uint32_t    sub_chars       = 0;     // its character vocabulary, the padding one last
    uint32_t    n_codebooks     = 0;
    uint32_t    codebook_size   = 0;
    uint32_t    latent          = 0;     // floats of an audio frame's latent
    uint32_t    mog_layers      = 0;     // mixture-of-Gaussians head
    uint32_t    mog_predictions = 0;
    uint32_t    mog_low_rank    = 0;
    uint32_t    mog_ff          = 0;
    float       mog_min_log_std = 0.0f;
    float       mog_eps         = 0.0f;
    float       guidance_scale  = 0.0f;
    float       top_p           = 0.0f;
    float       noise_scale     = 0.0f;
    float       exponent        = 0.0f;
    std::string voice;                   // the stored voice the agent speaks with
    uint32_t    voice_positions = 0;     // positions of its prompt

    // codec decoder
    uint32_t    codec_hidden    = 0;
    uint32_t    codec_mult[3]   = {};    // channels of a stage: codec_hidden * mult, the encoder's order
    uint32_t    codec_rates[3]  = {};    // its resampling factor
    uint32_t    codec_kernel    = 0;
    uint32_t    codec_blocks    = 0;     // per stage
    uint32_t    codec_n_fft     = 0;
    uint32_t    codec_hop       = 0;
    uint32_t    codec_samples_per_token = 0;
    uint32_t    out_sample_rate = 0;

    uint32_t    max_positions   = 6144;  // frames of a conversation: 8 min 11 s
    // What the attention caches of the LLM and of the speech generator's backbone are kept in:
    // F32, or BF16 in half the memory, rounded when a position is stored.
    ggml_type   kv_cache_type   = GGML_TYPE_F32;

    // PCM samples of the user's audio per frame
    int64_t frame_samples() const { return enc.chunk_frames() * mel.hop_length; }
};

//
// weights (pointers into the model's vwedjat::Weights; null when loaded without weights)
//

// Whether this tensor of the checkpoint can be BF16: the weight of a product of the LLM or of
// the speech generator's backbone, and the LLM's embedding table. Every other tensor is F32:
// the graphs add, scale or convolve it, or its network is kept in float32.
bool bf16_weight(const std::string & tensor);

// A weight a graph multiplies by, or with `table` takes rows of: F32, or BF16 where the device
// has the operation. Otherwise a std::runtime_error with the tensor's name in the file, or
// `place` for one made in memory.
void check_matrix_type(ggml_tensor * t, const std::string & place, ggml_backend_dev_t device, bool table = false);
// Any other weight: F32.
void check_f32_type(const ggml_tensor * t, const std::string & place);

struct LlmLayer {
    char          kind = '?';                                          // as in Params::llm_pattern
    ggml_tensor * norm = nullptr;                                      // before the block
    // 'M'
    ggml_tensor * in_proj = nullptr, * conv_w = nullptr, * conv_b = nullptr;
    ggml_tensor * a_log = nullptr, * d = nullptr, * dt_bias = nullptr; // per head
    ggml_tensor * inner_norm = nullptr, * out_proj = nullptr;
    // '-'
    ggml_tensor * up = nullptr, * down = nullptr;
    // '*'
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr;
};

struct LlmWeights {
    ggml_tensor *         embed = nullptr;                             // [llm_embd, llm_vocab]
    std::vector<LlmLayer> layers;
    ggml_tensor *         norm_f = nullptr;
    ggml_tensor *         lm_head = nullptr, * function_head = nullptr; // text channel, tool channel

    static LlmWeights declare(ModelLoader & ml, const Params & p);
};

// A pre-norm attention + gated MLP block, as the backbone and the subword encoder have it.
struct TtsLayer {
    ggml_tensor * att_norm = nullptr, * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr;
    ggml_tensor * q_norm = nullptr, * k_norm = nullptr;                // per head; the backbone only
    ggml_tensor * post_att_norm = nullptr;
    ggml_tensor * ff_norm = nullptr, * gate = nullptr, * up = nullptr, * down = nullptr, * post_ff_norm = nullptr;
};

struct MogBlock {
    ggml_tensor * pre_norm = nullptr, * gate = nullptr, * up = nullptr, * down = nullptr, * post_norm = nullptr;
};

struct TtsWeights {
    std::vector<TtsLayer> layers;
    ggml_tensor *         norm = nullptr;

    // a text token -> embedding: its characters through one encoder block, plus what kind of token it is
    ggml_tensor *         char_embed = nullptr;                        // [sub_embd, sub_chars]
    TtsLayer              sub_layer;
    ggml_tensor *         sub_norm = nullptr, * sub_proj = nullptr;
    ggml_tensor *         special_emb = nullptr;                       // [sub_embd, 3]: a row a value of Shared::special_flags
    ggml_tensor *         cont_emb = nullptr;                          // [sub_embd, 2]: starts a word, continues one

    // the frame's text and audio embeddings -> the backbone's input
    ggml_tensor *         fuse_audio_w = nullptr, * fuse_audio_b = nullptr, * fuse_text_w = nullptr, * fuse_text_b = nullptr;
    ggml_tensor *         fuse_gate = nullptr, * fuse_scale = nullptr, * fuse_norm = nullptr;

    // the backbone's output -> a mixture over latents
    std::vector<MogBlock> mog;
    ggml_tensor *         mog_norm = nullptr;
    ggml_tensor *         mog_logits = nullptr, * mog_mus = nullptr, * mog_logs = nullptr, * mog_else = nullptr;
    ggml_tensor *         mog_low_mat = nullptr;                       // [mog_low_rank, latent, mog_predictions]

    ggml_tensor *         bos_emb = nullptr, * null_emb = nullptr;
    ggml_tensor *         embed_code = nullptr;                        // latent -> tts_embd
    ggml_tensor *         rvq_embs = nullptr;                          // [latent, codebook_size, n_codebooks]
    ggml_tensor *         voice = nullptr;                             // [tts_embd, voice_positions], of Params::voice

    static TtsWeights declare(ModelLoader & ml, const Params & p);
};

struct CodecBlock {
    ggml_tensor * dw_w = nullptr, * dw_b = nullptr, * norm_w = nullptr, * norm_b = nullptr;
    ggml_tensor * pw1_w = nullptr, * pw1_b = nullptr, * pw2_w = nullptr, * pw2_b = nullptr;
};

struct CodecStage {
    ggml_tensor *           up = nullptr;                              // transposed conv, kernel = stride = the stage's rate
    std::vector<CodecBlock> blocks;
};

struct CodecWeights {
    struct Codebook { ggml_tensor * mus = nullptr, * variance = nullptr; };
    std::vector<Codebook>   codebooks;                                 // [latent, codebook_size] each
    std::vector<CodecStage> stages;                                    // in the decoder's order: the last rate first
    ggml_tensor *           out = nullptr;                             // -> magnitude and phase, codec_n_fft + 2 floats

    static CodecWeights declare(ModelLoader & ml, const Params & p);
};

// What load() read for the speech generator beside its weights.
struct TtsTables {
    std::vector<std::string> token_bytes;                    // per LLM token id, BpeTokenizer::token_bytes
    std::vector<int64_t>     special_flags, is_continuation; // as in Shared
    int64_t                  bos_eos_pad = 0, subword_pad = 0;
    std::vector<int64_t>     silence_codes;                  // n_codebooks
    int32_t                  eos_id   = 0;                   // the text token at which the codes before become silence
    int32_t                  pad_id   = 0;                   // the text token of the voice prompt's positions
    int32_t                  code_pad = 0;                   // "no code": adds nothing to a frame's embedding
};

// Everything the runners share. Read-only after load().
struct Shared {
    Params                         p;
    ggml_backend_dev_t             device = nullptr;                   // null when loaded without weights
    layers::FastConformerWeights   enc;
    layers::RnntWeights            rnnt;
    ggml_tensor *                  proj_w = nullptr, * proj_b = nullptr; // encoder frame -> the LLM's embedding
    LlmWeights                     llm;
    TtsWeights                     tts;
    CodecWeights                   codec;
    std::vector<float>             mel_fb, mel_window;                 // as stored: [n_mels][n_fft / 2 + 1], [win_length]
    std::vector<std::string>       rnnt_vocab;                         // the RNNT's text pieces, without blank
    std::unique_ptr<layers::BpeTokenizer> tokenizer;                   // the LLM's
    // Per LLM token id, for the subword encoder: which row of TtsWeights::special_emb (in the
    // published file 1 at <s>, 2 at the PAD token, 0 at </s> and the rest), and 1 when the token
    // continues a word. An id from a table's pad index on reads the entry at that index.
    std::vector<int64_t>           special_flags, is_continuation;
    int64_t                        bos_eos_pad = 0, subword_pad = 0;
    std::vector<int64_t>           silence_codes;                      // a frame of silence, a code a codebook
    std::vector<int64_t>           control_codes;                      // speech BOS, EOS, PAD: not codes of a codebook
    TtsTables                      tables;                             // tts_tables() of the above
};

//
// networks: each keeps what its `max_slots` conversations need on the device of its runner
//

// A position of a conversation for the LLM.
struct LlmInput {
    int           slot      = 0;
    const float * enc       = nullptr; // the frame's encoder output, enc.n_embd floats; null at a prompt position
    int32_t       prompt    = -1;      // there: the prompt token whose embedding stands in the audio's place
    int32_t       text_prev = 0;       // text and tool token of the position before; pad_id at position 0
    int32_t       func_prev = 0;       //   and after a prompt position
};

// The most likely token of the text head and of the tool head.
struct LlmOutput {
    int32_t text = 0, func = 0;
};

// Memory the graphs of a network may hold together. A graph is kept per shape of call (how many
// conversations, how many positions their attention reads) and grows with both.
inline constexpr size_t kGraphBytes = size_t(2) << 30;

// The keys and values of the LLM's attention blocks: every position of a conversation, laid
// out as the attention's products read them.
class VoiceChatThinkerKVCachePool : public KVCachePool {
public:
    static constexpr int kSelf = 0;

    VoiceChatThinkerKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots, int max_positions);
};

// The LLM, a position of each of several conversations per call. Keeps the Mamba-2 states and
// the attention keys and values of `max_slots` conversations, `max_positions` positions each.
// The runner is the LLM's own: its graphs take the runner's keys.
class VoiceChatLlm {
public:
    // p, w and the projection (Shared::proj_w, proj_b) outlive the object. Graphs used longest
    // ago are given back once all of them hold more than graph_bytes; the one in use is kept.
    VoiceChatLlm(const Params & p, const LlmWeights & w, ggml_tensor * proj_w, ggml_tensor * proj_b, GraphRunner & gr,
                 int max_slots, int max_positions, size_t graph_bytes = kGraphBytes);
    ~VoiceChatLlm();
    VoiceChatLlm(const VoiceChatLlm &) = delete;
    VoiceChatLlm & operator=(const VoiceChatLlm &) = delete;

    void reset_slot(int slot);         // the next step of this slot is position 0, and nothing of the conversation before is left
    int  positions(int slot) const;    // positions the slot's conversation has
    size_t graphs() const { return graphs_.size(); } // shapes of call that hold memory now
    // One position of each item's conversation, in one graph. At most one item a slot. A
    // conversation that has max_positions, or a frame with a value that is no number, is
    // refused (std::runtime_error) before any is stepped.
    void step(const std::vector<LlmInput> & items, std::vector<LlmOutput> & out);
    // n prompt positions of one conversation in one graph: tokens[0, n) follow the positions the slot
    // already has. Their outputs are not read (the reference predicts nothing at prompt positions).
    void prefill(int slot, const int32_t * tokens, int n);

    // Tests: step() also keeps, per item, the outputs of these blocks (llm_layers: after the final
    // norm, -1: the input of block 0, -2: the frame after the projection) and, with `logits`, both
    // heads' logits.
    void set_taps(const std::vector<int> & blocks, bool logits);
    const std::vector<float> & tap(size_t i) const;       // of blocks[i]: items * llm_embd floats
    const std::vector<float> & text_logits() const;       // items * llm_vocab
    const std::vector<float> & func_logits() const;

private:
    struct LayerState {                                   // of a block, for every slot
        ggml_tensor * conv = nullptr, * ssm = nullptr;    // 'M': the conv's last inputs, the scan's state
        int           attention = -1;                     // '*': its layer of the pool
    };
    struct Graph {                                        // the allocated graph of a shape
        uint64_t      generation = 0;                     // the runner's, for the key, when it was allocated
        uint64_t      used       = 0;                     // the call that last ran it
        ggml_cgraph * gf         = nullptr;
        ggml_tensor * enc = nullptr, * is_audio = nullptr, * is_prompt = nullptr;
        ggml_tensor * text_prev = nullptr, * func_prev = nullptr, * prompt = nullptr;
        ggml_tensor * slots = nullptr, * mask = nullptr;
        KVReadRows    past;                               // the conversations' first n_ctx positions
        KVWriteRows   next;                               // where the call's positions go
        ggml_tensor * text = nullptr, * func = nullptr;   // the tokens, or with the logits tap the logits; none for a prefill
        std::vector<ggml_tensor *> taps;
    };
    // T positions of each of B conversations: a step is 1 x B, a prefill T x 1
    void build(int64_t T, int64_t B, int64_t n_ctx, bool heads, uint64_t key);
    Graph & prepare(int64_t T, const std::vector<int> & slots, const std::vector<LlmInput> & columns, bool heads);
    ggml_tensor * mamba(ggml_context * ctx, const LlmLayer & L, const LayerState & st, ggml_tensor * h, const Graph & g,
                        int64_t T, int64_t B, std::vector<ggml_tensor *> & stores) const;
    ggml_tensor * attention(ggml_context * ctx, const LlmLayer & L, const LayerState & st, ggml_tensor * h, const Graph & g,
                            int64_t T, int64_t B, std::vector<ggml_tensor *> & stores) const;
    void check_slot(int slot) const;
    void check_token(int32_t token, int slot) const;
    int64_t length(int slot) const;      // positions of the slot's conversation
    void    advance(int slot, int64_t n); // a call computed n more

    const Params &            p_;
    const LlmWeights &        w_;
    ggml_tensor *             proj_w_, * proj_b_;
    GraphRunner &             gr_;
    int                       max_slots_, max_positions_;
    size_t                    graph_bytes_;
    std::vector<int64_t>      positions_;                 // per slot, of an LLM without attention: the pool counts otherwise
    std::vector<LayerState>   state_;                     // per block
    ggml_context *            ctx_ = nullptr;             // the Mamba-2 state tensors
    ggml_backend_buffer_t     buf_ = nullptr;             // on the runner's device
    std::unique_ptr<VoiceChatThinkerKVCachePool> kv_;     // none for a pattern without attention
    std::map<uint64_t, Graph> graphs_;
    uint64_t                  calls_ = 0;
    std::vector<int>          tap_blocks_;
    bool                      tap_logits_ = false;
    std::vector<std::vector<float>> taps_;
    std::vector<float>        text_logits_, func_logits_;
};

// A frame of a conversation for the transcript decoder.
struct TranscriptInput {
    int           slot = 0;
    const float * enc  = nullptr; // the frame's encoder output, enc.n_embd floats
};

// The user's words, a frame of each of several conversations per call: the RNN-T the
// checkpoint carries beside the LLM, which reads the same encoder frames.
class VoiceChatTranscript {
public:
    // p, w and vocab (Shared::rnnt, rnnt_vocab) outlive the object. The decoder's graphs take gr's keys.
    VoiceChatTranscript(const Params & p, const layers::RnntWeights & w, const std::vector<std::string> & vocab, GraphRunner & gr,
                        int max_slots);
    ~VoiceChatTranscript();

    void reset_slot(int slot);
    // One frame of each item, at most one item a slot: the tokens it adds to the user's
    // transcript (often none, at most rnnt.max_symbols).
    std::vector<std::vector<int32_t>> step(const std::vector<TranscriptInput> & items);
    // The pieces as text, a space where a word starts; continues the slot's text so far.
    std::string text(int slot, const std::vector<int32_t> & tokens);

private:
    void check_slot(int slot) const;
    struct Graph { // the frames' projection for a number of items
        uint64_t      generation = 0;
        ggml_cgraph * gf  = nullptr;
        ggml_tensor * enc = nullptr, * out = nullptr;
    };
    const Params &                p_;
    const layers::RnntWeights &   w_;
    std::unique_ptr<GraphRunner>  frames_gr_; // the projection's own: the decoder keys the caller's runner
    layers::RnntDecoder           decoder_;
    int                           max_slots_;
    std::map<int64_t, Graph>      graphs_;
    std::vector<float>            projected_;
};

// How a frame's latent is drawn from the mixture over it.
struct TtsSampling {
    float guidance    = 0.0f; // Params::guidance_scale: how far past the frame without its text
    float top_p       = 1.0f; // Params::top_p; not read when top_k > 0
    int   top_k       = 0;    // the components kept; 1: the most likely one
    float noise_scale = 0.0f; // Params::noise_scale
};

// A frame of a conversation for the speech generator.
struct TtsInput {
    int             slot       = 0;
    int32_t         text       = 0;       // the frame's text token
    // tests: the frame's draws, a pass after the other (mog_predictions uniform ones a pass,
    // latent normal ones), in place of the slot's own generator; both or neither
    const float *   uniform    = nullptr;
    const float *   normal     = nullptr;
    const int32_t * prev_codes = nullptr; // tests: the codes of the frame before, in place of the slot's own
};

// std::runtime_error for a tokenizer whose special tokens are not spelled in printable ASCII:
// the tables are per character, and only there a character is a byte.
TtsTables tts_tables(const Shared & s);

// The keys and values of the speech generator's blocks. A conversation is computed twice, with
// its text and without (the guidance weighs the two), so a slot has two of the pool's: each the
// voice prompt's positions, then a position a frame.
class VoiceChatTalkerKVCachePool : public KVCachePool {
public:
    static constexpr int kSelf = 0;

    VoiceChatTalkerKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots, int max_positions);

    // the pool's slot of a conversation with its text (0) or without (1)
    static int row(int slot, int without) { return 2 * slot + without; }
};

// The speech generator: a frame of audio codes for each text token of the LLM, in the stored
// voice. A conversation's first frame follows the voice prompt, which every slot starts with.
// The runner is the speech generator's own: its graphs take the runner's keys.
class VoiceChatTts {
public:
    // Computes the embedding of every text token and the voice prompt, once. The attention
    // window of the backbone is not implemented: NotImplemented for max_positions frames
    // that, after the voice prompt, would pass Params::tts_window.
    // Frame graphs used longest ago are given back once all of them hold more than graph_bytes;
    // the one in use is kept.
    VoiceChatTts(const Params & p, const TtsWeights & w, const TtsTables & tables, GraphRunner & gr, int max_slots, int max_positions,
                 size_t graph_bytes = kGraphBytes);
    ~VoiceChatTts();
    VoiceChatTts(const VoiceChatTts &) = delete;
    VoiceChatTts & operator=(const VoiceChatTts &) = delete;

    // A new conversation in the slot: nothing but the voice prompt behind it, and draws that
    // follow `seed`.
    void reset_slot(int slot, uint64_t seed);
    int  positions(int slot) const; // frames since
    size_t graphs() const { return frame_graphs_.size(); } // shapes of a frame's call that hold memory now

    // One frame of each item: n_codebooks codes each, into codes[i * n_codebooks]. Two items of
    // a slot, a slot, an id or a sampling value out of range are a std::logic_error; a
    // conversation at max_positions a std::runtime_error, before anything is written. A
    // std::runtime_error also when the mixture's logits come out as no numbers (a guidance too
    // large for float32): the call's conversations are then to be reset.
    void step(const std::vector<TtsInput> & items, const TtsSampling & sampling, std::vector<int32_t> & codes);

    // The codebooks a frame fills in each of its passes, the first ones first.
    const std::vector<int> & pass_codebooks() const { return pass_codebooks_; }
    // [llm_vocab + 1][tts_embd]: a row a text token, then the padding token's
    const std::vector<float> & subword_table() const { return table_; }
    // [2][voice_positions][tts_embd], with the text and without: the backbone's input and output over the voice prompt
    const std::vector<float> & voice_in() const { return voice_in_; }
    const std::vector<float> & voice_hidden() const { return voice_hidden_; }

    // tests: keep what the last step computed, per item
    void set_taps(bool on) { taps_ = on; }
    const std::vector<float> & tap_in() const { return tap_in_; }         // [2][tts_embd]: the backbone's input with the text, without
    const std::vector<float> & tap_hidden() const { return tap_hidden_; } // [2][tts_embd]: its output
    const std::vector<float> & tap_logits() const { return tap_logits_; } // [passes][mog_predictions]: after the guidance
    const std::vector<float> & tap_z() const { return tap_z_; }           // [passes][latent]: what the pass quantizes

private:
    struct Graph { // the allocated graph of a shape
        uint64_t      generation = 0, used = 0;
        ggml_cgraph * gf         = nullptr;
        // a frame: the codes before it, what else its audio and text sides are, where it is
        ggml_tensor * code_rows = nullptr, * code_mask = nullptr, * extra = nullptr, * text = nullptr;
        ggml_tensor * pos = nullptr, * mask = nullptr;
        KVReadRows    past; // the columns' first n_ctx positions
        KVWriteRows   next; // where the frame's go
        // a pass: the component drawn, its noise, the rows chosen so far
        ggml_tensor * g_in = nullptr, * component = nullptr, * normal = nullptr, * noise = nullptr, * acc_in = nullptr;
        ggml_tensor * hidden_in = nullptr, * guidance = nullptr;
        ggml_tensor * in = nullptr, * hidden = nullptr, * g = nullptr, * logits = nullptr, * z = nullptr, * acc = nullptr;
        std::vector<ggml_tensor *> codes; // a pass: of each of its codebooks
    };
    struct Frame { // a column pair of a frame graph: the next position of a slot, with the text and without
        int                  slot = 0;
        const int32_t *      codes    = nullptr; // n_codebooks, of the frame before
        const float *        extra    = nullptr; // tts_embd added to their embedding, or null
        const float *        text     = nullptr; // tts_embd: the text side
    };

    ggml_tensor * norm(ggml_context * ctx, ggml_tensor * x, const ggml_tensor * weight, float eps) const;
    ggml_tensor * gelu(ggml_context * ctx, ggml_tensor * x) const;
    ggml_tensor * mlp(ggml_context * ctx, ggml_tensor * x, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down) const;
    ggml_tensor * attention(ggml_context * ctx, uint32_t layer, ggml_tensor * x, const Graph & g, int64_t columns,
                            std::vector<ggml_tensor *> & stores) const;
    void          mog_head(ggml_context * ctx, ggml_tensor * x, int64_t N, Graph & g) const;
    void          build_frame(int64_t N, int64_t n_ctx, uint64_t key);
    void          build_pass(int64_t N, size_t pass, uint64_t key);
    void          release_graphs();
    void          compute_table(const TtsTables & tables);
    void          compute_voice(const TtsTables & tables);
    void          start_with_voice(int slot);
    Graph &       run_frame(const std::vector<Frame> & frames, float guidance);
    int64_t       length(int slot) const; // positions of the slot's conversation, the voice prompt's included
    void          check_slot(int slot) const;
    std::vector<float> flags_of(const TtsTables & tables, int64_t id) const;

    const Params &        p_;
    const TtsWeights &    w_;
    GraphRunner &         gr_;
    int                   max_slots_ = 0, max_positions_ = 0;
    size_t                graph_bytes_ = 0;
    bool                  precise_gelu_ = false;
    std::vector<int32_t>  silence_;
    int32_t               eos_id_ = 0, code_pad_ = 0;
    std::vector<int>      pass_codebooks_;
    ggml_context *        ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    std::unique_ptr<VoiceChatTalkerKVCachePool> kv_;
    std::map<const ggml_tensor *, ggml_tensor *> gain_; // a norm's weight -> 1 + weight
    ggml_tensor *         fuse_audio_ = nullptr, * fuse_text_ = nullptr; // sigmoid(gate), 1 - sigmoid(gate)
    float                 fuse_scale_ = 0.0f;                            // sigmoid(residual_scale)
    ggml_tensor *         code_norms_ = nullptr;     // [codebook_size, n_codebooks]: |row|^2
    std::vector<float>    table_, null_, cont_emb_, special_emb_, voice_in_, voice_hidden_;
    // per block [head_dim, heads, voice_positions, 2], on the device: what the voice prompt left
    // in the cache, as the pool takes a write
    std::vector<ggml_tensor *> voice_k_, voice_v_;
    struct VoiceGraph { // writes the voice prompt's keys and values into the two rows of a slot
        uint64_t      generation = 0;
        ggml_cgraph * gf         = nullptr;
        KVWriteRows   next;
    } voice_graph_;
    std::vector<std::vector<int32_t>> last_codes_;   // per slot, of its last frame
    std::vector<std::mt19937_64> rng_;               // per slot
    std::map<uint64_t, Graph> frame_graphs_, pass_graphs_; // per shape; a frame's grows with its conversations
    uint64_t              calls_ = 0;
    bool                  taps_ = false;
    std::vector<float>    tap_in_, tap_hidden_, tap_logits_, tap_z_;
};

// A frame of a conversation for the codec.
struct CodecInput {
    int             slot  = 0;
    const int32_t * codes = nullptr; // n_codebooks: a row of each codebook, or a control code for the codebook's silence code
};

// The codec's decoder as a stream: a frame of codes in, the frame's samples out. A slot keeps
// what its convolutions and the overlapping frames of its spectrum need of the frames before,
// so the samples are those of a decode of the whole signal, delay_samples() late. The runner
// is the codec's own: its graphs take the runner's keys.
class VoiceChatCodec {
public:
    // silence_codes: a code a codebook. control_codes: the ids that are no row of a codebook
    // (speech BOS, EOS, PAD); a frame that holds one is given the codebook's silence code there.
    VoiceChatCodec(const Params & p, const CodecWeights & w, const std::vector<int64_t> & silence_codes,
                   const std::vector<int64_t> & control_codes, GraphRunner & gr, int max_slots);
    ~VoiceChatCodec();
    VoiceChatCodec(const VoiceChatCodec &) = delete;
    VoiceChatCodec & operator=(const VoiceChatCodec &) = delete;

    void reset_slot(int slot); // a new conversation in the slot: nothing before its first frame

    // One frame of each item: codec_samples_per_token samples each, appended to out in item
    // order. A slot outside or twice, no codes or a code that is neither a row nor a control
    // code are a std::logic_error, before anything is written.
    void decode(const std::vector<CodecInput> & items, std::vector<float> & out);

    int delay_samples() const { return int(keep_ / 2 * p_.codec_hop); }

private:
    struct Graph { // of a number of items
        uint64_t      generation = 0;
        ggml_cgraph * gf         = nullptr;
        ggml_tensor * latent = nullptr, * slots = nullptr, * out = nullptr;
    };
    void build(int64_t items);
    void check_slot(int slot) const;

    const Params &        p_;
    const CodecWeights &  w_;
    GraphRunner &         gr_;
    int                   max_slots_ = 0;
    std::vector<int32_t>  silence_;
    std::vector<int64_t>  control_;
    ggml_context *        ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    std::vector<ggml_tensor *> up_;             // per stage [channels in, rate * channels]: its transposed conv as a matrix
    std::vector<ggml_tensor *> state_;          // per block [channels * (codec_kernel - 1), max_slots]: its last inputs
    std::vector<std::vector<float>> codebooks_; // per codebook [codebook_size][latent]
    size_t                spec_frames_ = 0;     // frames of the spectrum a frame of codes
    size_t                keep_ = 0;            // of them, the ones before a call that its samples overlap
    std::vector<float>    window_;              // [codec_n_fft]
    std::vector<double>   cos_, sin_;           // [codec_n_fft][codec_n_fft / 2 + 1]: the inverse transform
    std::vector<float>    envelope_;            // per sample of a call: the squared windows over it
    std::vector<std::vector<float>> tail_;      // per slot [keep_][codec_n_fft]: its last windowed frames
    std::map<int64_t, Graph> graphs_;
};

// Reads the hparams and refuses the variants this code does not implement; with a device,
// also declares every tensor, reads the tokenizer beside the checkpoint and loads the weights.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

//
// pipeline: what the model answers its Model interface with. `s` outlives what these return.
//
//   perception [session] -> thinker [session] -> talker [session] -> code2wav [session]
//
// Every stage runs a frame of a conversation a step, 80 ms of it in the published model, the
// frames of the conversations that have one waiting in one call of its network:
//   perception  frame_samples() PCM samples -> the encoder's frame, enc.n_embd floats
//   thinker     that frame -> the agent's text token of the position
//   talker      that token -> it and the frame's n_codebooks audio codes
//   code2wav    those -> codec_samples_per_token PCM samples at out_sample_rate, and the token's text
PipelineConfig               pipeline_config(const Shared & s);
std::unique_ptr<Scheduler>   create_scheduler(const Shared & s, const StageConfig & stage);
std::unique_ptr<ModelRunner> create_model_runner(const Shared & s, const StageConfig & stage);

} // namespace nemotronlabs_voicechat_s2s_streaming
} // namespace vwedjat
