// HiFi-GAN vocoder with F0 source (HiFT): mel -> PCM at Params::sample_rate.

#include "models/cosyvoice3/cosyvoice3.hpp"

#include <stdexcept>

namespace vwedjat::cosyvoice3 {

HiFT::HiFT(const Params & p) : p_(p) {}

std::vector<float> HiFT::forward(int slot, const std::vector<float> & mel) {
    (void) slot;
    (void) mel;
    // TODO: F0 predictor, source module, upsampling convs; keep the causal tail per slot
    throw std::logic_error("cosyvoice3: HiFT::forward not implemented");
}

void HiFT::reset_slot(int slot) {
    (void) slot;
    // TODO
}

} // namespace vwedjat::cosyvoice3
