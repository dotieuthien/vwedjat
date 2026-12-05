// Cache-aware FastConformer encoder.
//
// Per chunk: subsampling (conv, x subsampling) -> n_layer conformer blocks
// (FF / MHSA with left-context cache / conv module with causal cache / FF).
//
// Reference: NeMo-Speech.cpp (Apache-2.0), src/asr/encoder/
//   fastconformer.cpp, rel_pos_attention.cpp, cache_aware_encoder.cpp
// Port the stock-ggml path only (skip NEMO_SPEECH_CUDA_FAST_PATHS / planar Q8),
// as plain ggml graph code; keep their SPDX header on ported code.

#include "models/nemotron_asr/nemotron_asr.hpp"

#include <stdexcept>

namespace vwedjat::nemotron_asr {

Encoder::Encoder(const Params & p) : p_(p) {}

void Encoder::forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) {
    (void) batch;
    (void) inputs;
    // TODO: log-mel of inputs[i].pcm (keep the STFT tail per slot), then one ggml
    // graph for the batch, reading / writing the cache of item.slot
    throw std::logic_error("nemotron-asr: Encoder::forward not implemented");
}

void Encoder::reset_slot(int slot) {
    (void) slot;
    // TODO: zero the caches of this slot
}

} // namespace vwedjat::nemotron_asr
