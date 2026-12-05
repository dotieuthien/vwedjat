// Speech-token LLM (Qwen-style decoder). Text tokens + speaker prompt in,
// speech tokens out, one per decode step.

#include "models/cosyvoice3/cosyvoice3.hpp"

#include <stdexcept>

namespace vwedjat::cosyvoice3 {

Llm::Llm(const Params & p) : p_(p) {}

std::vector<int32_t> Llm::forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) {
    (void) batch;
    (void) inputs;
    // TODO: one ggml graph for the batch; KV cache of item.slot at item.pos; sample decode items
    throw std::logic_error("cosyvoice3: Llm::forward not implemented");
}

bool Llm::is_end_of_speech(int32_t token) const {
    return token == int32_t(p_.speech_vocab_size); // TODO: confirm the EOS id from the checkpoint
}

void Llm::reset_slot(int slot) {
    (void) slot;
    // TODO: clear the KV cache of this slot
}

} // namespace vwedjat::cosyvoice3
