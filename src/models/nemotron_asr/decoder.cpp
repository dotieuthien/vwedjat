// RNNT decoder: predictor (LSTM over emitted tokens) + joint network.
// Greedy: per encoder frame, emit tokens until blank or max_symbols_per_step.
//
// Reference: NeMo-Speech.cpp (Apache-2.0), src/asr/decoders/
//   rnnt_modules.cpp (predictor, joint, language prompt fusion), rnnt_greedy_decoder.cpp

#include "models/nemotron_asr/nemotron_asr.hpp"

#include <stdexcept>

namespace vwedjat::nemotron_asr {

Decoder::Decoder(const Params & p) : p_(p) {}

std::vector<std::vector<int32_t>> Decoder::greedy(const ScheduleBatch & batch) {
    (void) batch;
    // TODO: predictor state of item.slot, joint over the item's encoder frames
    throw std::logic_error("nemotron-asr: Decoder::greedy not implemented");
}

std::string Decoder::detokenize(const std::vector<int32_t> & tokens) const {
    (void) tokens;
    // TODO: join vocab pieces, "\xE2\x96\x81" (▁) -> space; drop the leading space of a stream
    throw std::logic_error("nemotron-asr: Decoder::detokenize not implemented");
}

void Decoder::reset_slot(int slot) {
    (void) slot;
    // TODO: reset the predictor state and the language prompt of this slot
}

} // namespace vwedjat::nemotron_asr
