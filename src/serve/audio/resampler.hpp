#pragma once

// Changes the sample rate of audio that arrives in pieces: a windowed-sinc low-pass filter,
// evaluated at the times of the output samples. The output does not depend on how the
// input is cut, and is not delayed against it.

#include <cstdint>
#include <vector>

namespace vwedjat {

class Resampler {
public:
    // Throws std::invalid_argument for a rate that is not positive.
    Resampler(int rate_in, int rate_out);

    // The output that can be computed so far: it stays 32 input samples (more when the rate
    // goes down) behind the input.
    std::vector<float> process(const std::vector<float> & in);
    // the rest; ceil(n_in * rate_out / rate_in) samples in all
    std::vector<float> finish();

private:
    std::vector<float> run(int64_t end); // outputs before input sample `end`, as far as the filter reaches

    int64_t            up_, down_;   // rate_out / rate_in, reduced
    int64_t            half_;        // input samples the filter reaches to each side
    std::vector<float> filter_;      // up_ phases of 2 * half_ coefficients; empty: equal rates
    std::vector<float> buffer_;      // input still needed
    int64_t            base_;        // input index of buffer_[0]
    int64_t            n_in_  = 0;
    int64_t            n_out_ = 0;
};

// a whole recording
std::vector<float> resample(const std::vector<float> & in, int rate_in, int rate_out);

} // namespace vwedjat
