#pragma once

// CosyVoice3 internals, shared by the files of this folder:
//   cosyvoice_3_tts_streaming.cpp  hparams, weights, pipeline, stage runners (glue)
//   frontend.cpp    text normalization, tokenizer
//   llm.cpp         speech-token LLM (Qwen2), KV cache per slot, sampling
//   flow.cpp        flow matching: speech tokens -> mel
//   hift.cpp        HiFi-GAN vocoder: mel -> PCM

#include <vwedjat/model_runner.hpp>

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <memory>
#include <random>
#include <string>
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

// Declared so that the checkpoint is checked whole; the networks are not written yet.
struct FlowWeights {
    std::vector<ggml_tensor *> all;
    static FlowWeights declare(ModelLoader & ml, const Params & p);
};

struct HiftWeights {
    std::vector<ggml_tensor *> all;
    static HiftWeights declare(ModelLoader & ml, const Params & p);
};

// Everything the runners share; the model owns it and outlives them.
struct Shared {
    Params             p;
    ggml_backend_dev_t device = nullptr; // where the weights are; null without weights
    LlmWeights         llm;
    FlowWeights        flow;
    HiftWeights        hift;
};

// Fills `s`: the hparams, and with a device the weights on it. `weights` owns the tensors.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

//
// networks
//

class Frontend {
public:
    explicit Frontend(const Params & p);

    std::vector<int32_t> tokenize(const std::string & text) const;

private:
    Params p_;
    // TODO: tokenizer vocab, normalization rules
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

// Qwen2 over mixed prefill / decode batches, a KV cache per slot, RAS sampling on the CPU.
class Llm {
public:
    // Context of a slot: the prompt and every generated token. Requests that need more fail.
    static constexpr int kMaxContext = 4096;

    Llm(const Shared & s, GraphRunner & gr, int max_slots);
    ~Llm();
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
        int                  n_kv        = 0;     // positions in the cache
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

    void    run(const std::vector<Row> & rows, const std::vector<int> & last_row_of_item,
                const std::vector<int> & slots_of_item);
    int32_t sample(Slot & slot);

    const Shared &        s_;
    GraphRunner &         gr_;
    std::vector<Slot>     slots_;
    ggml_context *        cache_ctx_ = nullptr;
    ggml_backend_buffer_t cache_buf_ = nullptr;
    std::vector<ggml_tensor *> k_cache_; // per layer {head_dim, kMaxContext, n_head_kv, max_slots}
    std::vector<ggml_tensor *> v_cache_; // per layer {kMaxContext, head_dim, n_head_kv, max_slots}: transposed
    bool                  greedy_ = false;
};

// Speech tokens -> mel, causal state per slot.
class Flow {
public:
    explicit Flow(const Params & p);

    std::vector<float> forward(int slot, const std::vector<int32_t> & tokens);
    void reset_slot(int slot);

private:
    Params p_;
    // TODO: the DiT estimator, the ODE solver steps, state per slot
};

// Mel -> PCM, causal state per slot.
class HiFT {
public:
    explicit HiFT(const Params & p);

    std::vector<float> forward(int slot, const std::vector<float> & mel);
    void reset_slot(int slot);

private:
    Params p_;
    // TODO: F0 predictor, source module, upsampling convs, state per slot
};

} // namespace vwedjat::cosyvoice_3_tts_streaming
