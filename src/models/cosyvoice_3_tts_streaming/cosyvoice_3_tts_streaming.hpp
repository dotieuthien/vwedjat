#pragma once

// CosyVoice3 internals, shared by the files of this folder:
//   cosyvoice_3_tts_streaming.cpp  hparams, weights, pipeline, stage runners (glue)
//   frontend.cpp    tokenizer, LLM input
//   llm.cpp         speech-token LLM (Qwen2), KV cache per slot, sampling
//   flow.cpp        flow matching: speech tokens -> mel
//   hift.cpp        HiFi-GAN vocoder: mel -> PCM
//   token2wav.cpp   the flow and HiFT on the streaming schedule, state per slot

#include <vwedjat/model_runner.hpp>

#include "core/kv_cache.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vwedjat {
class GraphRunner;
class ModelLoader;
class Weights;
} // namespace vwedjat

namespace vwedjat::cosyvoice_3_tts_streaming {

struct Params {
    uint32_t sample_rate     = 0; // vocoder output
    uint32_t token_rate      = 0; // speech tokens per second
    uint32_t token_mel_ratio = 0; // mel frames per speech token
    uint32_t chunk_tokens    = 0; // the flow's streaming chunk

    // LLM (Qwen2 decoder)
    uint32_t n_layer           = 0;
    uint32_t n_embd            = 0;
    uint32_t n_head            = 0;
    uint32_t n_head_kv         = 0;
    uint32_t n_ff              = 0;
    uint32_t n_text_vocab      = 0;
    float    rope_theta        = 0;
    float    rms_norm_eps      = 0;
    uint32_t speech_vocab_size = 0; // speech tokens; ids from here up are special and stop generation
    uint32_t n_speech_embd     = 0; // rows of the speech embedding and the head: speech tokens + special ones
    uint32_t sos_id            = 0; // speech embedding row that starts the input
    uint32_t task_id           = 0; // speech embedding row between the text and the prompt's speech tokens
    uint32_t end_of_prompt_id  = 0; // text token every prompt holds
    float    min_token_text_ratio = 0;
    float    max_token_text_ratio = 0;

    // sampling (ras_sampling)
    float    top_p    = 0;
    uint32_t top_k    = 0;
    uint32_t win_size = 0;
    float    tau_r    = 0;

    // flow
    uint32_t n_mel                  = 0;
    uint32_t spk_embed_dim          = 0;
    uint32_t pre_lookahead_len      = 0;
    uint32_t pre_lookahead_channels = 0;
    uint32_t dit_dim                = 0;
    uint32_t dit_depth              = 0;
    uint32_t dit_n_head             = 0;
    uint32_t dit_head_dim           = 0;
    uint32_t dit_ff_mult            = 0;
    uint32_t n_timesteps            = 0;
    float    cfg_rate               = 0;

    // HiFT
    uint32_t hift_channels = 0; // base_channels
    uint32_t nb_harmonics  = 0;
    uint32_t n_fft         = 0;
    uint32_t hop_len       = 0;
    uint32_t upsample_rates[3]         = {};
    uint32_t upsample_kernel_sizes[3]  = {};
    uint32_t resblock_kernel_sizes[3]  = {};
    uint32_t source_kernel_sizes[3]    = {};
    uint32_t f0_cond_channels          = 0;
    uint32_t conv_pre_look_right       = 0;

    uint32_t head_dim() const { return n_embd / n_head; }
};

//
// weights, declared with the shapes the hparams imply (ggml order)
//

struct LlmLayer {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * wq = nullptr, * bq = nullptr;
    ggml_tensor * wk = nullptr, * bk = nullptr;
    ggml_tensor * wv = nullptr, * bv = nullptr;
    ggml_tensor * wo = nullptr;
    ggml_tensor * ffn_norm = nullptr;
    ggml_tensor * w_gate = nullptr, * w_up = nullptr, * w_down = nullptr;
};

struct LlmWeights {
    ggml_tensor *         embed_text   = nullptr; // {n_embd, n_text_vocab}
    ggml_tensor *         embed_speech = nullptr; // {n_embd, n_speech_embd}
    std::vector<LlmLayer> layers;
    ggml_tensor *         norm = nullptr;
    ggml_tensor *         head = nullptr;         // {n_embd, n_speech_embd}

    static LlmWeights declare(ModelLoader & ml, const Params & p);
};

struct FlowBlock {
    ggml_tensor * ada_w = nullptr, * ada_b = nullptr; // AdaLayerNormZero: 6 x {dim} from the time embedding
    ggml_tensor * wq = nullptr, * bq = nullptr;
    ggml_tensor * wk = nullptr, * bk = nullptr;
    ggml_tensor * wv = nullptr, * bv = nullptr;
    ggml_tensor * wo = nullptr, * bo = nullptr;
    ggml_tensor * ff1_w = nullptr, * ff1_b = nullptr;
    ggml_tensor * ff2_w = nullptr, * ff2_b = nullptr;
};

struct FlowWeights {
    ggml_tensor * embed = nullptr;                         // {n_mel, speech_vocab_size}
    ggml_tensor * la1_w = nullptr, * la1_b = nullptr;      // pre-lookahead convs
    ggml_tensor * la2_w = nullptr, * la2_b = nullptr;
    ggml_tensor * spk_w = nullptr, * spk_b = nullptr;      // speaker embedding -> n_mel
    ggml_tensor * time1_w = nullptr, * time1_b = nullptr;  // timestep MLP
    ggml_tensor * time2_w = nullptr, * time2_b = nullptr;
    ggml_tensor * in_w = nullptr, * in_b = nullptr;        // [x, cond, mu, spk] -> dim
    ggml_tensor * pos1_w = nullptr, * pos1_b = nullptr;    // causal grouped conv position embedding
    ggml_tensor * pos2_w = nullptr, * pos2_b = nullptr;
    std::vector<FlowBlock> blocks;
    ggml_tensor * out_ada_w = nullptr, * out_ada_b = nullptr;
    ggml_tensor * out_w = nullptr, * out_b = nullptr;
    std::vector<float> noise;                              // {n_mel, noise_frames}: the ODE's start, by frame

    static FlowWeights declare(ModelLoader & ml, const Params & p);
};

struct HiftResBlock {
    ggml_tensor * c1w[3] = {}, * c1b[3] = {}, * c2w[3] = {}, * c2b[3] = {}; // dilated, then plain
    ggml_tensor * a1[3] = {}, * a2[3] = {};                                 // Snake alphas
};

struct HiftWeights {
    std::vector<float> source_w, source_b;                 // harmonics -> source, on the CPU
    ggml_tensor * conv_pre_w = nullptr, * conv_pre_b = nullptr;
    ggml_tensor * ups_w[3] = {}, * ups_b[3] = {};
    ggml_tensor * down_w[3] = {}, * down_b[3] = {};        // source STFT at each upsampling stage's rate
    int64_t       down[3] = {};
    HiftResBlock  source_res[3];
    HiftResBlock  res[9];                                  // 3 per upsampling stage
    ggml_tensor * conv_post_w = nullptr, * conv_post_b = nullptr;
    ggml_tensor * f0_w[5] = {}, * f0_b[5] = {};
    ggml_tensor * f0_cls_w = nullptr, * f0_cls_b = nullptr;

    static HiftWeights declare(ModelLoader & ml, const Params & p);
};

// A voice: what the reference frontend extracts from a prompt recording and its
// transcript. The converter computes it; the runtime has no speech tokenizer or speaker encoder.
struct Speaker {
    std::string          name;
    std::vector<int32_t> prompt_text;   // text tokens: the instruction, <|endofprompt|>, the transcript
    std::vector<int32_t> speech_tokens; // of the recording
    std::vector<float>   mel;           // {n_mel, token_mel_ratio * speech_tokens}
    std::vector<float>   embedding;     // {spk_embed_dim}, as the speaker encoder gives it
};

// Text -> tokens: Qwen2's byte-level BPE plus CosyVoice3's added special tokens.
struct Vocab {
    std::vector<std::string>                 tokens;   // by id, byte-level encoded
    std::unordered_map<std::string, int32_t> ids;
    std::unordered_map<std::string, int32_t> merges;   // "a b" -> rank
    std::vector<std::pair<std::string, int32_t>> specials; // matched in the text before BPE, longest first
};

// Everything the runners share; the model owns it and outlives them.
struct Shared {
    Params             p;
    ggml_backend_dev_t device = nullptr; // where the weights are; null without weights
    LlmWeights         llm;
    FlowWeights        flow;
    HiftWeights        hift;
    Vocab              vocab;
    std::vector<Speaker> speakers;  // the first is the default voice
};

// Fills `s`: the hparams, and with a device the weights on it. `weights` owns the tensors.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

//
// networks
//

class Frontend {
public:
    explicit Frontend(const Shared & s) : s_(s) {}

    // Byte-level BPE; special tokens in the text are kept whole.
    std::vector<int32_t> tokenize(const std::string & text) const;

    // The LLM input (LlmInput) for `text` in `speaker`'s voice.
    std::vector<int32_t> llm_input(const std::string & text, const Speaker & speaker) const;

private:
    std::vector<int32_t> bpe(const std::string & piece) const;

    const Shared & s_;
    // TODO: text normalization (numbers, symbols) and splitting long text into sentences
};

// The LLM's input, as the tts_engine stage receives it: one unit per token.
//   unit 0       the number of text tokens to speak (after the prompt's text): it sets the
//                least and the most speech tokens to generate
//   then         the input sequence: sos, prompt text + text, task_id, the prompt's speech
//                tokens. An id below n_text_vocab is a text token, n_text_vocab + i is row i
//                of the speech embedding.
struct LlmInput {
    static int32_t speech(const Params & p, int32_t id) { return int32_t(p.n_text_vocab) + id; }
};

// The LLM's keys and values, every layer: a slot's tokens appended one at a time, the prompt's
// and the generated ones, up to `capacity`. K as the scores read it, V transposed for the
// product with them.
class CosyVoice3LlmKVCachePool : public KVCachePool {
public:
    static constexpr int kSelf = 0;

    CosyVoice3LlmKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots, int64_t capacity);
};

// Qwen2 over mixed prefill / decode batches, a KV cache per slot, RAS sampling on the CPU.
class Llm {
public:
    // Context of a slot: the prompt and every generated token. Requests that need more fail.
    static constexpr int kMaxContext = 4096;

    Llm(const Shared & s, GraphRunner & gr, int max_slots);
    Llm(const Llm &) = delete;
    Llm & operator=(const Llm &) = delete;

    // One forward pass. A prefill item's input holds its next LlmInput units; a decode
    // item's is empty. Returns per item the sampled speech token, -1 for a prefill item,
    // or kEnd when the item's request has no more tokens (a stop token or its maximum).
    static constexpr int32_t kEnd = -2;
    std::vector<int32_t> forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs);

    void reset_slot(int slot);

    // Argmax instead of sampling: the same tokens as the reference with greedy decoding.
    void set_greedy(bool greedy) { greedy_ = greedy; }
    void seed(int slot, uint64_t seed) { slots_.at(size_t(slot)).rng.seed(seed); }

    // Logits of the slot's next token, after the slot's last forward (for tests).
    const std::vector<float> & logits(int slot) const { return slots_.at(size_t(slot)).logits; }

private:
    struct Slot {
        bool                 header_read = false; // unit 0 of the input
        int                  min_len     = 0;
        int                  max_len     = 0;
        std::vector<int32_t> generated;
        int32_t              pending     = -1;    // generated, not yet in the cache
        std::vector<float>   logits;              // of the next token; empty before the prompt is in
        std::mt19937_64      rng{0};
    };

    // One token's place in the batch's graph.
    struct Row {
        int     item;
        int     slot;
        int32_t id;   // LlmInput id
        int     pos;
    };

    // rows: the decode items' first, one each, then each prefill item's in a run
    void    run(const std::vector<Row> & rows, int n_decode, const std::vector<int> & last_row_of_item);
    int32_t sample(Slot & slot);

    const Shared &        s_;
    GraphRunner &         gr_;
    std::vector<Slot>     slots_;
    CosyVoice3LlmKVCachePool kv_;
    bool                  greedy_ = false;
};

// What the flow's DiT computes for a voice's prompt alone, at every Euler step: under the
// chunk-causal mask a frame of a whole chunk of the prompt, whose tokens' lookahead is in the
// prompt too, sees nothing that comes after it, so its keys and values are the same in every
// call that is not the last. Two slots a voice: the guided half of the batch, then the other.
class CosyVoice3FlowKVCachePool : public KVCachePool {
public:
    static constexpr int kAttention    = 0; // n_timesteps x dit_depth layers
    static constexpr int kConvPosition = 1; // per step: the last frames into conv_pos_embed's two convs, as k and v

    CosyVoice3FlowKVCachePool(const Params & p, ggml_backend_dev_t device, int n_voices, int64_t capacity);
};

// Flow matching (CausalMaskedDiffWithDiT): speech tokens -> mel frames, n_timesteps Euler
// steps of the DiT with classifier-free guidance, the prompt's mel as the condition.
class Flow {
public:
    Flow(const Shared & s, GraphRunner & gr);

    // Mel frames {n_mel, n} of `tokens` after the speaker's prompt. finalize = false: the
    // last pre_lookahead_len tokens are lookahead only, and attention is chunk-causal, and a
    // voice of Shared::speakers starts past its prompt's prefix_frames(), computed once.
    std::vector<float> inference(const Speaker & spk, const std::vector<int32_t> & tokens, bool finalize);

    // Frames of the prompt in whole chunks of the mask whose tokens' lookahead is in the prompt.
    int64_t prefix_frames(const Speaker & spk) const;
    // Off: every call computes every frame (for tests).
    void set_prefix_cache(bool on) { use_prefix_ = on; }

private:
    enum class Pass {
        Whole,  // every frame
        Fill,   // the prefix only, into the cache
        Cached, // the frames past the prefix, attending to the cache
    };
    std::vector<float> run(const Speaker & spk, int voice, const std::vector<int32_t> & tokens, bool finalize, Pass pass);

    const Shared &                             s_;
    GraphRunner &                              gr_;
    std::unique_ptr<CosyVoice3FlowKVCachePool> kv_;     // null without weights or without a prefix
    std::vector<bool>                          filled_; // per voice
    bool                                       use_prefix_ = true;
};

// Mel -> PCM (CausalHiFTGenerator.inference).
class HiFT {
public:
    HiFT(const Shared & s, GraphRunner & gr);

    // PCM of the mel frames {n_mel, T}: decode(mel, f0(mel, T, finalize), finalize).
    // finalize = false: the last lookahead_frames() frames only look ahead.
    std::vector<float> inference(const std::vector<float> & mel, int64_t T, bool finalize);

    // F0 of each frame from frame `from` on; finalize = false: of all but the last frames,
    // which it looks ahead to. The predictor is causal past its lookahead, so it runs over
    // the frames from `from` and the few before them only.
    std::vector<float> f0(const std::vector<float> & mel, int64_t T, bool finalize, int64_t from = 0);
    // PCM of the first f0.size() mel frames, whose F0 is given, from sample `from` on;
    // finalize = false: but the last conv_pre_look_right + 1 frames'. The network runs over
    // the frames from `from` and the context_frames() before them; the source's phase is
    // added up from frame 0, so the samples are those of a call over every frame.
    std::vector<float> decode(const std::vector<float> & mel, const std::vector<float> & f0, bool finalize,
                              int64_t from = 0);

    int64_t samples_per_frame() const;
    int64_t lookahead_frames() const;
    // Frames before a sample that decode reads: the longest causal path from the PCM back
    // through the convolutions to the mel or the source, and the STFT's and iSTFT's windows.
    int64_t context_frames() const;

private:
    // STFT of the source, its frames from those of mel frame `from` on: {frames, n_fft + 2}.
    std::vector<float> source_stft(const std::vector<float> & f0, int64_t from) const;

    const Shared & s_;
    GraphRunner &  gr_;
};

// Streaming speech tokens -> PCM per slot, as CosyVoice2Model.tts streams: the flow runs
// once token_hop tokens and the lookahead are there (the first hop padded so that prompt +
// hop is whole chunks; the hop doubles up to 4 chunks, and grows by the chunks that wait
// when tokens come faster than the flow runs), over every token so far; HiFT runs
// over the new mel and the context its convolutions read, and the samples not given yet
// come out.
// TODO: keep the flow's state instead of recomputing it from the start (O(n^2)).
class Token2Wav {
public:
    static constexpr int32_t kEndOfSpeech = -1; // closes a slot's token stream

    Token2Wav(const Shared & s, GraphRunner & gr) : s_(s), flow_(s, gr), hift_(s, gr) {}

    void reset_slot(int slot, const Speaker & speaker);
    // Takes the slot's next tokens (kEndOfSpeech last when the stream ends) and returns the
    // PCM they complete, possibly none. Runs the flow at most once: a hop takes in the whole
    // chunks that wait past it, and the end of speech takes every token left.
    std::vector<float> push(int slot, const std::vector<int32_t> & tokens);

private:
    struct Slot {
        const Speaker *      speaker = nullptr;
        std::vector<int32_t> tokens;
        int                  token_offset = 0;
        int                  hop          = 0;
        std::vector<float>   mel;          // {n_mel, frames} after the prompt, given to HiFT so far
        std::vector<float>   f0;           // of the mel frames HiFT saw with their lookahead: never recomputed
        int64_t              speech_offset = 0;
        bool                 done = false;
    };
    std::vector<float> step(Slot & st, int n_tokens, bool finalize);

    const Shared &    s_;
    Flow              flow_;
    HiFT              hift_;
    std::vector<Slot> slots_;
};

} // namespace vwedjat::cosyvoice_3_tts_streaming
