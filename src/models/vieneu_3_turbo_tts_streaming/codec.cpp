// MOSS audio tokenizer decoder: per frame, the sum over codebooks of each code's
// codebook vector projected to rvq_dim, then to code_dim; then the decoder stages, each a
// causal transformer (layer norm, rope, layer scales) with a finite attention context,
// followed by a patch that spreads every step over `patch` samples; samples_per_frame
// PCM samples per frame at the end.

#include "models/vieneu_3_turbo_tts_streaming/vieneu_3_turbo_tts_streaming.hpp"

#include <stdexcept>

namespace vwedjat::vieneu_3_turbo_tts_streaming {

Codec::Codec(const Shared & s) : s_(s) {}

std::vector<float> Codec::forward(int slot, const std::vector<int32_t> & codes) {
    (void) slot;
    (void) codes;
    (void) s_;
    // TODO: the stages over the slot's new frames, keys and values of the last
    // context_s seconds kept per stage; the channels (number_channels) to mono
    throw std::logic_error("vieneu-3-turbo-tts-streaming: Codec::forward not implemented");
}

void Codec::reset_slot(int slot) {
    (void) slot;
    // TODO: clear the attention context of this slot
}

} // namespace vwedjat::vieneu_3_turbo_tts_streaming
