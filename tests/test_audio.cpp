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

    // raw PCM16 and base64, as the realtime API receives audio
    const std::vector<float> pcm = decode_pcm16(std::string("\x00\x80\xff\x7f\x00\x00", 6));
    CHECK(pcm.size() == 3 && pcm[0] == -1.0f && pcm[1] == 32767.0f / 32768.0f && pcm[2] == 0.0f);
    CHECK(decode_pcm16(encode_pcm16({0.25f, -0.5f}))[1] == -0.5f);
    threw = false;
    try { decode_pcm16("abc"); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);
    CHECK(decode_base64("aGVsbG8gd29ybGQ=") == "hello world");
    CHECK(decode_base64("aGVsbG8gd29ybGQ") == "hello world"); // padding is optional
    CHECK(decode_base64("_-8=") == "\xff\xef");              // URL-safe alphabet
    threw = false;
    try { decode_base64("aGV*"); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);
    CHECK(encode_base64("hello world") == "aGVsbG8gd29ybGQ=");
    CHECK(encode_base64("") == "");
    const std::string bytes("\x00\xff\x10\x80\x7f", 5);
    for (size_t n = 0; n <= bytes.size(); ++n) { // every padding length
        const std::string part = bytes.substr(0, n);
        CHECK(encode_base64(part).size() % 4 == 0);
        CHECK(decode_base64(encode_base64(part)) == part);
    }
    return 0;
}
