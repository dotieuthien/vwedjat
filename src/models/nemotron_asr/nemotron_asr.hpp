#pragma once

// Nemotron 3.5 ASR internals, shared by the files of this folder:
//   nemotron_asr.cpp  hparams, pipeline, stage runner (glue)
//   encoder.cpp       cache-aware FastConformer
//   decoder.cpp       RNNT predictor + joint, greedy decode, detokenize

#include <vwedjat/model_runner.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace vwedjat::nemotron_asr {

struct Params {
    uint32_t sample_rate   = 0;
    uint32_t n_mels        = 0;
    uint32_t n_layer       = 0;
    uint32_t n_embd        = 0;
    uint32_t subsampling   = 1;
    uint32_t right_context = 0; // encoder frames
    uint32_t vocab_size    = 0;
    uint32_t n_prompts     = 0; // language prompts
    uint32_t hop_length    = 0; // samples per mel frame

    // mel frames per streaming step: (right context + 1) encoder frames
    int64_t chunk_frames() const { return int64_t(right_context + 1) * subsampling; }
    // the same in PCM samples, the unit of the asr stage
    int64_t chunk_samples() const { return chunk_frames() * hop_length; }
};

// Cache-aware FastConformer: one chunk per item, attention / conv caches per slot.
class Encoder {
public:
    explicit Encoder(const Params & p);

    // inputs[i].pcm: the new samples of item i. TODO: return encoder frames per item
    void forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs);

    void reset_slot(int slot); // a new stream starts in this slot

private:
    Params p_;
    // TODO: weights, cache pool [max_slots x n_layer x ...]
};

// RNNT predictor + joint, greedy decode over the encoder frames of each item.
class Decoder {
public:
    explicit Decoder(const Params & p);

    // text tokens emitted for each item
    std::vector<std::vector<int32_t>> greedy(const ScheduleBatch & batch);

    // tokens -> text, SentencePiece style ("▁" starts a word)
    std::string detokenize(const std::vector<int32_t> & tokens) const;

    void reset_slot(int slot);

private:
    Params p_;
    // TODO: weights, predictor state per slot, vocab (asr.tokenizer.vocab)
};

} // namespace vwedjat::nemotron_asr
