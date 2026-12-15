#pragma once

// VieNeu-TTS v3 Turbo internals, shared by the files of this folder:
//   vieneu_3_turbo_tts_streaming.cpp  hparams, weights, pipeline, stage runners
//   g2p.cpp       sea-g2p (Vietnamese/English text -> phonemes), loaded at run time
//   frontend.cpp  text chunks, phoneme tokenizer, prompt
//   engine.cpp    semantic backbone + acoustic decoder: one frame of 16 codes per step
//   codec.cpp     MOSS audio tokenizer decoder: codes -> 48 kHz PCM, streaming

#include <vwedjat/model_runner.hpp>

#include "core/model_loader.hpp"

#include <ggml.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

class Weights;

namespace vieneu_3_turbo_tts_streaming {

// One stage of the codec decoder: a causal transformer, then an upsampling patch.
struct CodecStage {
    uint32_t input_dim  = 0; // the transformer's input_proj: input_dim -> d_model
    uint32_t output_dim = 0; // its output_proj: d_model -> output_dim
    uint32_t n_layers   = 0;
    float    context_s  = 0; // attention context, seconds of audio
    uint32_t patch      = 0; // the PatchedPretransform after it
};

struct Params {
    // semantic backbone (Qwen3 decoder)
    uint32_t hidden = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, ff = 0;
    float    rope_theta = 0, rms_eps = 0;
    // acoustic decoder: one frame's EOS and codes, codebook by codebook
    uint32_t local_layers = 0, local_heads = 0, local_ff = 0;
    // vocabularies and special tokens
    uint32_t text_vocab = 0, audio_vocab = 0, n_vq = 0, speaker_dim = 0;
    int32_t  text_prompt_start = 0, text_prompt_end = 0, speech_start = 0, speech_end = 0, audio_pad = 0;
    std::map<std::string, int32_t> styles; // speaking style -> token
    // codec (MOSS audio tokenizer)
    uint32_t sample_rate = 0, samples_per_frame = 0, channels = 0;
    uint32_t code_dim = 0, rvq_dim = 0, codebook_dim = 0, codebook_size = 0, codec_d_model = 0, codec_ff = 0, codec_heads = 0;
    uint32_t first_patch = 0;               // the PatchedPretransform before the first stage
    std::vector<CodecStage> codec_stages;   // in decoding order
};

struct LayerWeights {
    ggml_tensor * attn_norm = nullptr, * ffn_norm = nullptr;
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr; // backbone: separate q, k, v
    ggml_tensor * qkv = nullptr;                                         // acoustic decoder: fused
    ggml_tensor * q_norm = nullptr, * k_norm = nullptr;
    ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr;
};

struct CodecLayerWeights {
    ggml_tensor * norm1_w = nullptr, * norm1_b = nullptr, * norm2_w = nullptr, * norm2_b = nullptr;
    ggml_tensor * in_proj = nullptr, * out_proj = nullptr; // attention: q, k, v in one; out
    ggml_tensor * ffn_up = nullptr, * ffn_down = nullptr;
    ggml_tensor * scale1 = nullptr, * scale2 = nullptr;    // layer scales
};

struct CodecStageWeights {
    ggml_tensor * input_proj = nullptr, * output_proj = nullptr;
    std::vector<CodecLayerWeights> layers;
};

struct ModelWeights {
    ggml_tensor * text_embd = nullptr;              // also the text head (tied)
    std::vector<ggml_tensor *> audio_embd;          // per codebook; also its head (tied)
    std::vector<LayerWeights> backbone;
    ggml_tensor * backbone_norm = nullptr;
    std::vector<LayerWeights> acoustic;
    ggml_tensor * acoustic_norm = nullptr, * slot_pos = nullptr;
    ggml_tensor * xvec_w = nullptr, * xvec_b = nullptr, * xvec_norm_w = nullptr, * xvec_norm_b = nullptr;
    // codec decoder
    std::vector<ggml_tensor *> codebooks;           // [codebook_dim, codebook_size] each
    std::vector<ggml_tensor *> rvq_out_w;           // codebook_dim -> rvq_dim (weight norm folded)
    std::vector<ggml_tensor *> rvq_out_b;
    ggml_tensor * quant_out_w = nullptr, * quant_out_b = nullptr; // rvq_dim -> code_dim
    std::vector<CodecStageWeights> codec;

    static ModelWeights declare(ModelLoader & ml, const Params & p);
};

// The phoneme tokenizer: a byte-level BPE (tokenizer.json of the reference).
struct Vocab {
    std::vector<std::string> tokens; // by id
    std::vector<std::string> merges; // "a b", by rank
};

struct Shared {
    Params       p;
    ModelWeights w;
    Vocab        vocab;
};

// sea-g2p's C API (https://github.com/pnnbao97/sea-g2p, include/sea_g2p.h), loaded at
// run time so that the other models run without it.
class SeaG2p {
public:
    // the library next to the binary and its dictionary sea_g2p.bin; throws
    // std::runtime_error when either is missing or of another ABI
    SeaG2p();
    ~SeaG2p();
    SeaG2p(const SeaG2p &) = delete;
    SeaG2p & operator=(const SeaG2p &) = delete;

    std::string phonemize(const std::string & text, bool punc_norm = true) const;
    std::string normalize(const std::string & text, bool punc_norm = true) const;

private:
    struct Api;
    std::string run(void * fn, const std::string & text, bool punc_norm, const char * what) const;

    std::unique_ptr<Api> api_;
    void *               handle_ = nullptr;
};

// Text -> phoneme tokens of one chunk, with the prompt tokens around them.
class Frontend {
public:
    explicit Frontend(const Shared & s);
    std::vector<int32_t> tokenize(const std::string & text) const;

private:
    const Shared & s_;
    // TODO: sentence chunks of up to 256 characters with their pauses, sea-g2p, the
    // byte-level BPE of tokenizer.json, the prompt layout of the reference
};

// Semantic backbone + acoustic decoder over the slots of a batch.
class Engine {
public:
    explicit Engine(const Shared & s);
    // Prefill items: a prompt into the KV cache of item.slot. Decode items: one frame
    // of n_vq codes each, or an empty vector at the end of speech.
    std::vector<std::vector<int32_t>> forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs);
    void reset_slot(int slot);

private:
    const Shared & s_;
    // TODO: KV cache per slot, sampling (temperature, top-k, top-p, repetition penalty
    // over the last 64 frames), the speaker embedding of the request
};

// MOSS audio tokenizer decoder: frames of codes -> PCM, causal state per slot.
class Codec {
public:
    explicit Codec(const Shared & s);
    std::vector<float> forward(int slot, const std::vector<int32_t> & codes);
    void reset_slot(int slot);

private:
    const Shared & s_;
    // TODO: the attention context of each stage per slot
};

} // namespace vieneu_3_turbo_tts_streaming
} // namespace vwedjat
