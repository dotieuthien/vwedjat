// WAV encode / decode round trip, the resampler, and the encoders of the speech endpoint.

#include "serve/audio/audio.hpp"
#include "serve/audio/audio_encoder.hpp"
#include "serve/audio/resampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vwedjat;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

static std::vector<float> tone(double hz, int rate, size_t n) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = float(0.5 * std::sin(2.0 * 3.14159265358979323846 * hz * double(i) / rate));
    return out;
}

static void test_resampler() {
    const int rates[][2] = {{48000, 24000}, {24000, 48000}, {48000, 8000}, {44100, 16000}, {24000, 16000}, {16000, 24000}, {48000, 44100}};
    for (const auto & [in, out] : rates) {
        const std::vector<float> x = tone(1000.0, in, size_t(in / 4) + 7);
        const std::vector<float> y = resample(x, in, out);
        CHECK(y.size() == size_t((int64_t(x.size()) * out + in - 1) / in));
        // the same tone at the new rate, in time with the input; the ends ring against the silence around them
        const std::vector<float> want = tone(1000.0, out, y.size());
        for (size_t i = size_t(out / 50); i + size_t(out / 50) < y.size(); ++i) CHECK(std::fabs(y[i] - want[i]) < 1e-3f);

        // in pieces, as a model generates it
        Resampler r(in, out);
        std::vector<float> z;
        const size_t sizes[] = {1, 0, 700, 13, 2048};
        for (size_t at = 0, k = 0; at < x.size(); ++k) {
            const size_t n = std::min(sizes[k % 5], x.size() - at);
            const std::vector<float> part = r.process({x.begin() + std::ptrdiff_t(at), x.begin() + std::ptrdiff_t(at + n)});
            z.insert(z.end(), part.begin(), part.end());
            at += n;
        }
        const std::vector<float> rest = r.finish();
        z.insert(z.end(), rest.begin(), rest.end());
        CHECK(z == y);
    }
    // what the lower rate cannot hold is gone, not folded back into it
    const std::vector<float> alias = resample(tone(5000.0, 48000, 48000), 48000, 8000);
    for (size_t i = 200; i + 200 < alias.size(); ++i) CHECK(std::fabs(alias[i]) < 1e-3f);
    CHECK(resample({}, 48000, 8000).empty());
    CHECK(resample({0.1f, 0.2f}, 24000, 24000) == (std::vector<float>{0.1f, 0.2f}));
}

static uint64_t le(const std::string & b, size_t at, int bytes) {
    uint64_t v = 0;
    for (int i = bytes - 1; i >= 0; --i) v = (v << 8) | uint8_t(b.at(at + size_t(i)));
    return v;
}

static void test_encoders() {
    for (const std::string & format : audio_formats()) {
        for (int rate : {8000, 16000, 24000, 48000}) {
            // pieces that are no whole number of frames
            const std::vector<float> x = tone(440.0, rate, size_t(rate) + 123);
            const auto encoder = make_audio_encoder(format, rate);
            std::string file;
            for (size_t at = 0; at < x.size(); at += 1000) {
                file += encoder->encode({x.begin() + std::ptrdiff_t(at), x.begin() + std::ptrdiff_t(std::min(at + 1000, x.size()))});
            }
            file += encoder->finish();
            if (format == "pcm") CHECK(file == encode_pcm16(x));
            if (format == "wav") CHECK(file == wav_stream_header(rate) + encode_pcm16(x));
            if (format == "mp3") CHECK(uint8_t(file[0]) == 0xff && (uint8_t(file[1]) & 0xe0) == 0xe0); // a frame, no tag before it
            if (format == "opus") { // page by page: in order, one stream, and the exact length at the end
                size_t at = 0, pages = 0;
                uint64_t granule = 0, flags = 0;
                while (at < file.size()) {
                    CHECK(file.compare(at, 4, "OggS") == 0);
                    flags = le(file, at + 5, 1);
                    CHECK((flags & 2) == (pages == 0 ? 2u : 0u));
                    CHECK(le(file, at + 6, 8) >= granule);
                    granule = le(file, at + 6, 8);
                    CHECK(le(file, at + 14, 4) == le(file, 14, 4) && le(file, at + 18, 4) == pages);
                    const size_t segments = size_t(le(file, at + 26, 1));
                    size_t body = 0;
                    for (size_t k = 0; k < segments; ++k) body += size_t(le(file, at + 27 + k, 1));
                    at += 27 + segments + body;
                    ++pages;
                }
                CHECK(at == file.size() && (flags & 4));
                CHECK(file.compare(28, 8, "OpusHead") == 0);
                CHECK(granule - le(file, 28 + 10, 2) == uint64_t(x.size()) * 48000 / uint64_t(rate));
            }
        }
        make_audio_encoder(format, 24000)->finish(); // no audio at all
        // a rate the format does not have becomes one it has
        CHECK(make_audio_encoder(format, 24000)->sample_rate() == 24000);
        CHECK(make_audio_encoder(format, 44100)->sample_rate() == (format == "opus" ? 48000 : 44100));
        CHECK(make_audio_encoder(format, 12345)->sample_rate() == (format == "opus" || format == "mp3" ? 48000 : 12345));
    }
}

int main() {
    test_resampler();
    test_encoders();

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
