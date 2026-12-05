// WAV encode / decode round trip.

#include "serve/audio.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

using namespace vwedjat;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

int main() {
    const std::vector<float> samples = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 2.0f};
    const std::string wav = encode_wav(samples, 24000);
    CHECK(wav.size() == 44 + samples.size() * 2);
    CHECK(encode_pcm16(samples).size() == samples.size() * 2);

    const Audio audio = decode_wav(wav);
    CHECK(audio.sample_rate == 24000);
    CHECK(audio.samples.size() == samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        const float expected = std::fmax(-1.0f, std::fmin(1.0f, samples[i])); // clipped
        CHECK(std::fabs(audio.samples[i] - expected) < 1e-3f);
    }

    bool threw = false;
    try {
        decode_wav("not a wav file at all");
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
    return 0;
}
