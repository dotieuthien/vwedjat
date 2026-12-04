// Flow matching: speech tokens -> mel frames (DiT estimator, ODE solver steps).

#include "models/cosyvoice3/cosyvoice3.hpp"

#include <stdexcept>

namespace vwedjat::cosyvoice3 {

Flow::Flow(const Params & p) : p_(p) {}

std::vector<float> Flow::forward(int slot, const std::vector<int32_t> & tokens) {
    (void) slot;
    (void) tokens;
    // TODO: token embedding + upsampling, estimator over N solver steps, keep the causal tail per slot
    throw std::logic_error("cosyvoice3: Flow::forward not implemented");
}

void Flow::reset_slot(int slot) {
    (void) slot;
    // TODO
}

} // namespace vwedjat::cosyvoice3
