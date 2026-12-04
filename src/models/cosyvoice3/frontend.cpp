// Text frontend: normalization (numbers, symbols, per language) + tokenizer.

#include "models/cosyvoice3/cosyvoice3.hpp"

#include <stdexcept>

namespace vwedjat::cosyvoice3 {

Frontend::Frontend(const Params & p) : p_(p) {}

std::vector<int32_t> Frontend::tokenize(const std::string & text) const {
    (void) text;
    // TODO: normalize, then tokenize with the LLM's text vocab
    throw std::logic_error("cosyvoice3: Frontend::tokenize not implemented");
}

} // namespace vwedjat::cosyvoice3
