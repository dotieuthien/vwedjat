#pragma once

// CosyVoice3 internals, shared by the files of this folder:
//   cosyvoice3.cpp  hparams, pipeline, stage runners (glue)
//   frontend.cpp    text normalization, tokenizer
//   llm.cpp         speech-token LLM, KV cache per slot
//   flow.cpp        flow matching: speech tokens -> mel
//   hift.cpp        HiFi-GAN vocoder: mel -> PCM

#include <vwedjat/model_runner.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace vwedjat::cosyvoice3 {

struct Params {
    uint32_t sample_rate       = 0; // vocoder output
    uint32_t n_layer           = 0; // LLM
    uint32_t n_embd            = 0; // LLM
    uint32_t speech_vocab_size = 0; // speech token codebook
    uint32_t token_rate        = 0; // speech tokens per second
};

class Frontend {
public:
    explicit Frontend(const Params & p);

    std::vector<int32_t> tokenize(const std::string & text) const;

private:
    Params p_;
    // TODO: tokenizer vocab, normalization rules
};

// Mixed prefill / decode batches, KV cache per slot.
class Llm {
public:
    explicit Llm(const Params & p);

    // one forward pass; inputs[i].tokens are the text tokens of prefill item i.
    // Returns a sampled speech token per decode item, -1 for prefill items.
    std::vector<int32_t> forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs);

    bool is_end_of_speech(int32_t token) const;
    void reset_slot(int slot);

private:
    Params p_;
    // TODO: weights, KV cache pool
};

// Speech tokens -> mel, causal state per slot.
class Flow {
public:
    explicit Flow(const Params & p);

    std::vector<float> forward(int slot, const std::vector<int32_t> & tokens);
    void reset_slot(int slot);

private:
    Params p_;
    // TODO: weights, state per slot
};

// Mel -> PCM, causal state per slot.
class HiFT {
public:
    explicit HiFT(const Params & p);

    std::vector<float> forward(int slot, const std::vector<float> & mel);
    void reset_slot(int slot);

private:
    Params p_;
    // TODO: weights, state per slot
};

} // namespace vwedjat::cosyvoice3
