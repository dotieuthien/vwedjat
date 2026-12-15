// Semantic backbone (a Qwen3 decoder: RMSNorm, GQA with q/k norms and rope, SwiGLU) and
// acoustic decoder. Per frame of 80 ms the acoustic decoder takes the backbone's last
// hidden state and the speech-start embedding, gives the end-of-speech test (through the
// text head, tied to text_embeddings) and the first code, then one code per codebook
// (heads tied to audio_embeddings, a learned slot position per codebook). The frame's
// codes, summed with their embeddings and the projected speaker vector, are the next
// backbone input.

#include "models/vieneu_3_turbo_tts_streaming/vieneu_3_turbo_tts_streaming.hpp"

#include <stdexcept>

namespace vwedjat::vieneu_3_turbo_tts_streaming {

Engine::Engine(const Shared & s) : s_(s) {}

std::vector<std::vector<int32_t>> Engine::forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) {
    (void) batch;
    (void) inputs;
    (void) s_;
    // TODO: one ggml graph for the batch: prefill items into the KV cache of item.slot,
    // one frame for every decode item; sampling with temperature, top-k, top-p and a
    // repetition penalty over the last 64 frames; the speaker embedding of the request
    throw std::logic_error("vieneu-3-turbo-tts-streaming: Engine::forward not implemented");
}

void Engine::reset_slot(int slot) {
    (void) slot;
    // TODO: clear the KV cache and the repetition history of this slot
}

} // namespace vwedjat::vieneu_3_turbo_tts_streaming
