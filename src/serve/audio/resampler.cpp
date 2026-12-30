#include "serve/audio/resampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace vwedjat {
namespace {

constexpr double kPi        = 3.14159265358979323846;
constexpr int    kCrossings = 32;   // zero crossings of the sinc to each side
constexpr double kBeta      = 9.0;  // Kaiser window: some 90 dB of stop band
constexpr double kCutoff    = 0.91; // of the lower Nyquist rate: the transition band ends at it

// modified Bessel function of the first kind, order 0
double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 64; ++k) {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        if (term < 1e-12 * sum) break;
    }
    return sum;
}

} // namespace

Resampler::Resampler(int rate_in, int rate_out) {
    if (rate_in <= 0 || rate_out <= 0) {
        throw std::invalid_argument("invalid sample rate");
    }
    const int64_t gcd = std::gcd(rate_in, rate_out);
    up_   = rate_out / gcd;
    down_ = rate_in / gcd;
    half_ = 0;
    if (up_ != down_) {
        const double scale = std::min(1.0, double(rate_out) / rate_in); // the lower rate over the input's
        half_ = int64_t(std::ceil(kCrossings / scale));
        const double cutoff = kCutoff * scale;
        filter_.resize(size_t(up_ * 2 * half_));
        for (int64_t phase = 0; phase < up_; ++phase) {
            float * row = filter_.data() + phase * 2 * half_;
            double sum = 0.0;
            std::vector<double> h(size_t(2 * half_));
            for (int64_t k = 0; k < 2 * half_; ++k) {
                const double t = double(k - half_ + 1) - double(phase) / double(up_); // input sample - output time
                const double w = t / double(half_);
                const double x = kPi * cutoff * t;
                const double sinc = std::fabs(x) < 1e-9 ? 1.0 : std::sin(x) / x;
                h[size_t(k)] = std::fabs(w) >= 1.0 ? 0.0 : sinc * bessel_i0(kBeta * std::sqrt(1.0 - w * w));
                sum += h[size_t(k)];
            }
            for (int64_t k = 0; k < 2 * half_; ++k) row[k] = float(h[size_t(k)] / sum); // a constant stays as it is
        }
    }
    buffer_.assign(size_t(half_), 0.0f); // silence before the start
    base_ = -half_;
}

std::vector<float> Resampler::run(int64_t end) {
    std::vector<float> out;
    const int64_t width = 2 * half_;
    for (;; ++n_out_) {
        const int64_t at    = n_out_ * down_ / up_;
        const int64_t phase = n_out_ * down_ % up_;
        const int64_t first = at - half_ + 1; // of the input samples under the filter
        if (at >= end || first + width > base_ + int64_t(buffer_.size())) break;
        const float * x = buffer_.data() + (first - base_);
        const float * h = filter_.data() + phase * width;
        float sum = 0.0f;
        for (int64_t k = 0; k < width; ++k) sum += x[k] * h[k];
        out.push_back(sum);
    }
    const int64_t keep = n_out_ * down_ / up_ - half_ + 1; // the next output needs the input from here
    if (keep > base_) {
        const int64_t drop = std::min(keep - base_, int64_t(buffer_.size()));
        buffer_.erase(buffer_.begin(), buffer_.begin() + std::ptrdiff_t(drop));
        base_ += drop;
    }
    return out;
}

std::vector<float> Resampler::process(const std::vector<float> & in) {
    if (filter_.empty()) return in;
    buffer_.insert(buffer_.end(), in.begin(), in.end());
    n_in_ += int64_t(in.size());
    return run(n_in_);
}

std::vector<float> Resampler::finish() {
    if (filter_.empty()) return {};
    buffer_.insert(buffer_.end(), size_t(half_), 0.0f); // silence after the end
    return run(n_in_);
}

std::vector<float> resample(const std::vector<float> & in, int rate_in, int rate_out) {
    Resampler r(rate_in, rate_out);
    std::vector<float> out = r.process(in);
    const std::vector<float> rest = r.finish();
    out.insert(out.end(), rest.begin(), rest.end());
    return out;
}

} // namespace vwedjat
