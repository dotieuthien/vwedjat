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

    // a WAV sent before its length is known: the same header but for the two sizes
    const std::string head = wav_stream_header(24000), unknown(4, char(0xff));
    CHECK(head.size() == 44);
    CHECK(head.substr(4, 4) == unknown && head.substr(40, 4) == unknown);
    CHECK(head.substr(0, 4) == wav.substr(0, 4) && head.substr(8, 32) == wav.substr(8, 32));

    // raw PCM16 and base64, as the realtime API receives audio
    const std::vector<float> pcm = decode_pcm16(std::string("\x00\x80\xff\x7f\x00\x00", 6));
    CHECK(pcm.size() == 3 && pcm[0] == -1.0f && pcm[1] == 32767.0f / 32768.0f && pcm[2] == 0.0f);
    CHECK(decode_pcm16(encode_pcm16({0.25f, -0.5f}))[1] == -0.5f);
    threw = false;
    try { decode_pcm16("abc"); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);
    CHECK(decode_base64("aGVsbG8gd29ybGQ=") == "hello world");
    CHECK(decode_base64("aGVsbG8gd29ybGQ") == "hello world"); // padding is optional
    CHECK(encode_base64("") == "" && encode_base64("f") == "Zg==" && encode_base64("fo") == "Zm8=" && encode_base64("foo") == "Zm9v");
    CHECK(encode_base64("\xff\xef") == "/+8=");
    CHECK(decode_base64("_-8=") == "\xff\xef");              // URL-safe alphabet
    threw = false;
    try { decode_base64("aGV*"); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw);
    return 0;
}
