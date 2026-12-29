#include "layers/batch_norm.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace vwedjat::layers {

BatchNormFold fold_batch_norm(const std::vector<float> & weight, const std::vector<float> & bias,
                              const std::vector<float> & mean, const std::vector<float> & var, float eps,
                              const std::vector<float> & input_bias) {
    const size_t n = weight.size();
    if (bias.size() != n || mean.size() != n || var.size() != n || (!input_bias.empty() && input_bias.size() != n)) {
        throw std::logic_error("fold_batch_norm: " + std::to_string(n) + " weights, " + std::to_string(bias.size()) +
                               " biases, " + std::to_string(mean.size()) + " means, " + std::to_string(var.size()) +
                               " variances, " + std::to_string(input_bias.size()) + " input biases");
    }
    BatchNormFold f;
    f.scale.resize(n);
    f.shift.resize(n);
    for (size_t j = 0; j < n; ++j) {
        const float in = input_bias.empty() ? 0.0f : input_bias[j];
        f.scale[j] = weight[j] / std::sqrt(var[j] + eps);
        f.shift[j] = bias[j] + (in - mean[j]) * f.scale[j];
    }
    return f;
}

} // namespace vwedjat::layers
