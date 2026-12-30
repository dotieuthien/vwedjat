// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Log-mel features as the model's feature extractor computes them on the CPU: dither,
// pre-emphasis, centered STFT with a Hann window, Slaney mel filters, log, then zero mean and
// unit variance per mel bin over the utterance.
//
// The dither is noise of 1e-5 whose generator is seeded with the number of samples, so an
// utterance always gets the same: it is part of the features, and it is what stands in for a
// signal in digital silence. dither() draws what torch.randn does on a CPU.

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include "layers/mel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>

namespace vwedjat::cohere_transcribe_2 {

namespace {

constexpr double kPi          = 3.14159265358979323846;
constexpr float  kLogGuard    = 1.0f / (1 << 24);
constexpr float  kStdGuard    = 1e-5f;
constexpr size_t kNormalBlock = 16; // torch turns 16 uniform values at a time into normal ones

// log(x), x in (0, 1], and the cosine and sine of 2 pi t, t in [0, 1), to a few units in the
// last place of a float. Without branches or calls, so that a loop over them is vectorized: the
// C library's took most of the time of the features.
float fast_log(float x) {
    int32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const int32_t e = (bits - 0x3f3504f3) >> 23; // x = m 2^e, m in [sqrt(1/2), sqrt(2))
    bits -= e * (1 << 23);
    float m;
    std::memcpy(&m, &bits, sizeof m);
    const float f = m - 1.0f, z = f * f;
    float y = 7.0376836292e-2f; // Cephes logf
    y = y * f - 1.1514610310e-1f;
    y = y * f + 1.1676998740e-1f;
    y = y * f - 1.2420140846e-1f;
    y = y * f + 1.4249322787e-1f;
    y = y * f - 1.6668057665e-1f;
    y = y * f + 2.0000714765e-1f;
    y = y * f - 2.4999993993e-1f;
    y = y * f + 3.3333331174e-1f;
    return f + (y * f * z - 0.5f * z) + float(e) * 0.69314718056f;
}

void fast_cos_sin(float t, float & c, float & s) {
    const int32_t q = int32_t(t * 4.0f + 0.5f); // the nearest quarter turn, and the rest in radians
    const float   r = (t - float(q) * 0.25f) * float(2.0 * kPi), z = r * r;
    const float   sr = r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f - z * 1.9515295891e-4f)); // Cephes sinf, cosf
    const float   cr = 1.0f - 0.5f * z + z * z * (4.166664568298827e-2f + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f));
    const float   u = (q & 1) ? sr : cr, v = (q & 1) ? cr : sr;
    c = ((q + 1) & 2) ? -u : u;
    s = (q & 2) ? -v : v;
}

// torch.randn(n) of a CPU generator seeded with n, n >= 16
std::vector<float> dither(size_t n) {
    std::mt19937 gen{uint32_t(n)};
    const auto uniform = [&] { return float(gen() & 0xFFFFFFu) * (1.0f / (1 << 24)); };
    const auto to_normal = [](float * x) { // Box-Muller, 8 pairs
        constexpr size_t half = kNormalBlock / 2;
        float re[half], im[half];
        for (size_t j = 0; j < half; ++j) {
            const float radius = std::sqrt(-2.0f * fast_log(1.0f - x[j]));
            float c, s;
            fast_cos_sin(x[j + half], c, s);
            re[j] = radius * c;
            im[j] = radius * s;
        }
        std::copy_n(re, half, x);
        std::copy_n(im, half, x + half);
    };
    std::vector<float> x(n);
    for (float & v : x) v = uniform();
    for (size_t i = 0; i + kNormalBlock <= n; i += kNormalBlock) to_normal(x.data() + i);
    if (n % kNormalBlock != 0) { // the last block again, from new values
        float * last = x.data() + n - kNormalBlock;
        for (size_t j = 0; j < kNormalBlock; ++j) last[j] = uniform();
        to_normal(last);
    }
    return x;
}

constexpr int64_t kLanes = 8; // frames that go through the FFT together

// a, b = a + w b, a - w b for kLanes complex numbers; b is `apart` values after a
void butterfly(float * re, float * im, int64_t apart, float wr, float wi) {
    float ar[kLanes], ai[kLanes], tr[kLanes], ti[kLanes]; // local: nothing they could overlap with
    for (int64_t l = 0; l < kLanes; ++l) {
        ar[l] = re[l];
        ai[l] = im[l];
    }
    for (int64_t l = 0; l < kLanes; ++l) {
        const float br = re[apart + l], bi = im[apart + l];
        tr[l] = br * wr - bi * wi;
        ti[l] = br * wi + bi * wr;
    }
    for (int64_t l = 0; l < kLanes; ++l) re[l] = ar[l] + tr[l];
    for (int64_t l = 0; l < kLanes; ++l) im[l] = ai[l] + ti[l];
    for (int64_t l = 0; l < kLanes; ++l) re[apart + l] = ar[l] - tr[l];
    for (int64_t l = 0; l < kLanes; ++l) im[apart + l] = ai[l] - ti[l];
}

} // namespace

Fbank::Fbank(const Params & p) : p_(p) {
    const int n = int(p.n_fft), win = int(p.win_length), bins = n / 2 + 1;
    if (n < 2 || (n & (n - 1)) != 0 || win < 2 || win > n || p.hop_length == 0 || p.n_mels == 0) {
        throw std::runtime_error("cohere-transcribe-2: features with n_fft " + std::to_string(n) + ", win_length " +
                                 std::to_string(win) + ", hop_length " + std::to_string(p.hop_length) + ", " +
                                 std::to_string(p.n_mels) + " mel bins: n_fft must be a power of 2, no shorter than the "
                                 "window, and none may be 0");
    }
    window_.assign(size_t(n), 0.0f);
    for (int i = 0; i < win; ++i) {
        window_[size_t((n - win) / 2 + i)] = float(0.5 * (1.0 - std::cos(2.0 * kPi * i / (win - 1))));
    }
    mel_ = layers::mel_filter_bank(bins, p.n_mels, 0.0, p.sample_rate / 2.0, p.sample_rate, layers::MelNorm::Slaney,
                                   layers::MelScale::Slaney);
    for (uint32_t m = 0; m < p.n_mels; ++m) {
        const float * row = mel_.data() + size_t(m) * size_t(bins);
        int first = 0, last = bins;
        while (first < bins && row[first] == 0.0f) ++first;
        while (last > first && row[last - 1] == 0.0f) --last;
        mel_range_.emplace_back(first, last);
    }
    for (int k = 0; k < n / 2; ++k) {
        twiddle_re_.push_back(float(std::cos(-2.0 * kPi * k / n)));
        twiddle_im_.push_back(float(std::sin(-2.0 * kPi * k / n)));
    }
    reversed_.assign(size_t(n), 0);
    for (int i = 1; i < n; ++i) reversed_[size_t(i)] = (reversed_[size_t(i / 2)] / 2) | ((i & 1) ? n / 2 : 0);
}

std::vector<float> Fbank::compute(const std::vector<float> & pcm) const {
    const int64_t T = p_.mel_frames(int64_t(pcm.size())), M = p_.n_mels;
    if (T < 2 || pcm.size() < kNormalBlock) return {};
    const int n = int(p_.n_fft), bins = n / 2 + 1;

    // dither, then pre-emphasis, between the n_fft / 2 zeros a centered STFT puts around
    std::vector<float> x(pcm.size() + size_t(n), 0.0f);
    {
        float * y = x.data() + n / 2;
        std::copy(pcm.begin(), pcm.end(), y);
        if (p_.dither > 0.0f) {
            const std::vector<float> noise = dither(pcm.size());
            for (size_t i = 0; i < pcm.size(); ++i) y[i] += p_.dither * noise[i];
        }
        for (size_t i = pcm.size(); i-- > 1;) y[i] -= p_.preemph * y[i - 1];
    }

    // kLanes frames at a time, value i of each next to those of the others: every loop over the
    // lanes is vectorized
    std::vector<float> out(size_t(T * M)), re(size_t(n * kLanes)), im(size_t(n * kLanes));
    for (int64_t first = 0; first < T; first += kLanes) {
        const int64_t lanes = std::min(kLanes, T - first);
        std::fill(re.begin(), re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        for (int i = 0; i < n; ++i) {
            const size_t  j = size_t(reversed_[size_t(i)]);
            const float * sample = x.data() + first * int64_t(p_.hop_length) + int64_t(j);
            for (int64_t l = 0; l < lanes; ++l) re[size_t(i * kLanes + l)] = sample[l * int64_t(p_.hop_length)] * window_[j];
        }
        for (int half = 1; half < n; half *= 2) { // radix-2 FFT
            const int step = n / (2 * half);
            for (int i = 0; i < n; i += 2 * half) {
                for (int k = 0; k < half; ++k) {
                    const float wr = twiddle_re_[size_t(k * step)], wi = twiddle_im_[size_t(k * step)];
                    butterfly(re.data() + (i + k) * kLanes, im.data() + (i + k) * kLanes, half * kLanes, wr, wi);
                }
            }
        }
        for (int64_t i = 0; i < bins * kLanes; ++i) re[size_t(i)] = re[size_t(i)] * re[size_t(i)] + im[size_t(i)] * im[size_t(i)];
        for (int64_t m = 0; m < M; ++m) {
            const float * filter = mel_.data() + m * bins;
            float sum[kLanes] = {};
            for (int k = mel_range_[size_t(m)].first; k < mel_range_[size_t(m)].second; ++k) {
                for (int64_t l = 0; l < kLanes; ++l) sum[l] += filter[k] * re[size_t(k * kLanes + l)];
            }
            for (int64_t l = 0; l < lanes; ++l) out[size_t((first + l) * M + m)] = std::log(sum[l] + kLogGuard);
        }
    }

    // over the frames of each mel bin
    std::vector<double> mean(size_t(M), 0.0), var(size_t(M), 0.0);
    const auto each = [&](const auto & f) {
        for (int64_t t = 0; t < T; ++t) {
            float * row = out.data() + t * M;
            for (size_t m = 0; m < size_t(M); ++m) f(row[m], mean[m], var[m]);
        }
    };
    each([](float & v, double & sum, double &) { sum += v; });
    for (double & v : mean) v /= double(T);
    each([](float & v, double & mu, double & sum) { sum += (v - mu) * (v - mu); });
    std::vector<float> scale;
    for (const double v : var) scale.push_back(1.0f / (float(std::sqrt(v / double(T - 1))) + kStdGuard));
    for (int64_t t = 0; t < T; ++t) {
        for (size_t m = 0; m < size_t(M); ++m) out[size_t(t * M) + m] = (out[size_t(t * M) + m] - float(mean[m])) * scale[m];
    }
    return out;
}

} // namespace vwedjat::cohere_transcribe_2
