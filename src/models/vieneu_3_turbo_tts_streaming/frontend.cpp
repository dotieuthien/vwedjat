// Text -> prompt tokens of one chunk: sentence chunks, sea-g2p phonemes, the byte-level
// BPE of the vocabulary (Shared::vocab), the prompt layout of the reference.

#include "models/vieneu_3_turbo_tts_streaming/vieneu_3_turbo_tts_streaming.hpp"

#include <stdexcept>

namespace vwedjat::vieneu_3_turbo_tts_streaming {

Frontend::Frontend(const Shared & s) : s_(s) {}

std::vector<int32_t> Frontend::tokenize(const std::string & text) const {
    (void) text;
    (void) s_;
    // TODO: chunks of up to 256 characters (measured after sea-g2p normalization) with
    // their pauses; SeaG2p::phonemize; BPE over Shared::vocab; the prompt around them
    // (text_prompt_start, phonemes, text_prompt_end, speech_start) and a style token
    throw std::logic_error("vieneu-3-turbo-tts-streaming: Frontend::tokenize not implemented");
}

} // namespace vwedjat::vieneu_3_turbo_tts_streaming
