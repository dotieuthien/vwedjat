// A BatchNorm at inference, folded once when the weights load.

#pragma once

#include <vector>

namespace vwedjat::layers {

struct BatchNormFold {
    std::vector<float> scale, shift; // per channel
};

// With its running statistics a BatchNorm is a scale and a shift per channel:
//     (x - mean) / sqrt(var + eps) * weight + bias  =  x * scale + shift
// The four vectors are the checkpoint's weight, bias, running_mean and running_var; eps is
// the layer's (torch.nn.BatchNorm1d: 1e-5). input_bias: the bias of the layer the norm
// follows (a conv's), which then goes into the shift, so that x is that layer's output
// without it; empty when it has none.
BatchNormFold fold_batch_norm(const std::vector<float> & weight, const std::vector<float> & bias,
                              const std::vector<float> & mean, const std::vector<float> & var, float eps,
                              const std::vector<float> & input_bias = {});

} // namespace vwedjat::layers
