// Blocks shared by models (src/layers/), against values from their reference.

#include "layers/batch_norm.hpp"
#include "layers/mel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using namespace vwedjat::layers;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// max |a - b| / max |b|
static double rel_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double diff = 0, scale = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff  = std::max(diff, double(std::fabs(a[i] - b[i])));
        scale = std::max(scale, double(std::fabs(b[i])));
    }
    return diff / scale;
}

static void test_mel_filter_bank() {
    // librosa.filters.mel(sr=16000, n_fft=16, n_mels=4, htk=..., norm=..., dtype=np.float32):
    // 4 filters of 9 bins each, the layout mel_filter_bank returns
    const std::vector<float> slaney = {
        0, 0.00060509576f, 0, 0, 0, 0, 0, 0, 0,
        0, 0.000735213573f, 0.000335861492f, 0, 0, 0, 0, 0, 0,
        0, 0, 0.000467264035f, 0.000425715203f, 9.68099994e-05f, 0, 0, 0, 0,
        0, 0, 0, 0.000122674988f, 0.000299228821f, 0.000284318347f, 0.000189545564f, 9.47727822e-05f, 0,
    };
    const std::vector<float> htk = {
        0, 0.287192225f, 0, 0, 0, 0, 0, 0, 0,
        0, 0.712807775f, 0.377933115f, 0, 0, 0, 0, 0, 0,
        0, 0, 0.622066915f, 0.747706056f, 0.267099112f, 0, 0, 0, 0,
        0, 0, 0, 0.252293915f, 0.732900858f, 0.871017873f, 0.580678582f, 0.290339291f, 0,
    };
    const auto a = mel_filter_bank(9, 4, 0.0, 8000.0, 16000.0, MelNorm::Slaney, MelScale::Slaney);
    const auto b = mel_filter_bank(9, 4, 0.0, 8000.0, 16000.0, MelNorm::None, MelScale::Htk);
    std::printf("mel_filter_bank: slaney %.2e, htk %.2e relative to librosa\n", rel_diff(a, slaney), rel_diff(b, htk));
    CHECK(rel_diff(a, slaney) < 1e-6);
    CHECK(rel_diff(b, htk) < 1e-6);

    // the scales invert each other; slaney is linear below 1 kHz
    for (MelScale s : {MelScale::Htk, MelScale::Kaldi, MelScale::Slaney}) {
        for (double hz : {0.0, 440.0, 1000.0, 7999.0}) CHECK(std::fabs(mel_to_hertz(hertz_to_mel(hz, s), s) - hz) < 1e-6);
    }
    CHECK(std::fabs(hertz_to_mel(600.0, MelScale::Slaney) - 9.0) < 1e-12);
}

// a BatchNorm with its running statistics, folded to a scale and a shift
static void test_fold_batch_norm() {
    const std::vector<float> weight = {2.0f, 1.0f, -0.5f}, bias = {1.0f, 0.0f, 0.25f};
    const std::vector<float> mean = {3.0f, -1.0f, 0.5f}, var = {4.0f, 0.25f, 9.0f};

    // without eps the numbers are exact: scale = weight / sqrt(var), shift = bias - mean * scale
    const BatchNormFold exact = fold_batch_norm(weight, bias, mean, var, 0.0f);
    CHECK((exact.scale == std::vector<float>{1.0f, 2.0f, -0.5f / 3.0f}));
    CHECK(exact.shift[0] == -2.0f && exact.shift[1] == 2.0f);

    // x * scale + shift is the norm's own formula
    const float eps = 1e-5f;
    const BatchNormFold f = fold_batch_norm(weight, bias, mean, var, eps);
    for (float x : {-2.0f, 0.0f, 0.7f, 5.0f}) {
        for (size_t j = 0; j < weight.size(); ++j) {
            const float norm = (x - mean[j]) / std::sqrt(var[j] + eps) * weight[j] + bias[j];
            CHECK(std::fabs(x * f.scale[j] + f.shift[j] - norm) < 1e-6f);
        }
    }

    // the bias of the layer before the norm goes into the shift: the norm of (x + input_bias)
    const std::vector<float> input_bias = {0.5f, 1.0f, -2.0f};
    const BatchNormFold g = fold_batch_norm(weight, bias, mean, var, eps, input_bias);
    CHECK(g.scale == f.scale);
    for (size_t j = 0; j < weight.size(); ++j) {
        const float norm = (0.7f + input_bias[j] - mean[j]) / std::sqrt(var[j] + eps) * weight[j] + bias[j];
        CHECK(std::fabs(0.7f * g.scale[j] + g.shift[j] - norm) < 1e-6f);
    }

    // vectors of different lengths are a caller's mistake
    bool threw = false;
    try {
        fold_batch_norm(weight, bias, {3.0f, -1.0f}, var, eps);
    } catch (const std::logic_error &) {
        threw = true;
    }
    CHECK(threw);
}

int main() {
    test_mel_filter_bank();
    test_fold_batch_norm();
    std::printf("test_layers: ok\n");
    return 0;
}
