#pragma once

// Nemotron 3.5 ASR internals, shared by the files of this folder:
//   nemotron_asr.cpp  hparams, pipeline, stage runner (glue)
//   encoder.cpp       cache-aware FastConformer
//   decoder.cpp       RNNT predictor + joint, greedy decode

#include <vwedjat/scheduler.hpp>

#include <cstdint>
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

    // mel frames per streaming step: (right context + 1) encoder frames
    int64_t chunk_frames() const { return int64_t(right_context + 1) * subsampling; }
};

// Cache-aware FastConformer: one chunk per item, attention / conv caches per slot.
class Encoder {
public:
    explicit Encoder(const Params & p);

    // TODO: mel chunk of each item as input, encoder frames per item as output
    void forward(const Batch & batch);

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
    std::vector<std::vector<int32_t>> greedy(const Batch & batch);

    void reset_slot(int slot);

private:
    Params p_;
    // TODO: weights, predictor state per slot
};

} // namespace vwedjat::nemotron_asr
