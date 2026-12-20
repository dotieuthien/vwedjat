#include "serve/audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace vwedjat {
namespace {

uint32_t read_le(const std::string & b, size_t pos, int bytes) {
    uint32_t v = 0;
    for (int i = bytes - 1; i >= 0; --i) {
        v = (v << 8) | uint8_t(b[pos + i]);
    }
    return v;
}

void write_le(std::string & out, uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) {
        out.push_back(char((value >> (i * 8)) & 0xff));
    }
}

int16_t to_pcm16(float x) {
    x = std::clamp(x, -1.0f, 1.0f);
    return int16_t(std::lrint(x * 32767.0f));
}

} // namespace

Audio decode_wav(const std::string & b) {
    if (b.size() < 12 || b.compare(0, 4, "RIFF") != 0 || b.compare(8, 4, "WAVE") != 0) {
        throw std::runtime_error("not a WAV file");
    }

    int format = 0, channels = 0, bits = 0;
    Audio audio;
    size_t data_pos = 0, data_size = 0;

    // walk the chunks: "fmt " and "data" are the ones we need
    for (size_t pos = 12; pos + 8 <= b.size();) {
        const std::string id = b.substr(pos, 4);
        const size_t size    = read_le(b, pos + 4, 4);
        const size_t body    = pos + 8;
        if (id == "fmt " && size >= 16 && body + 16 <= b.size()) {
            format            = int(read_le(b, body, 2));
            channels          = int(read_le(b, body + 2, 2));
            audio.sample_rate = int(read_le(b, body + 4, 4));
            bits              = int(read_le(b, body + 14, 2));
            if (format == 0xFFFE && size >= 26 && body + 26 <= b.size()) {
                format = int(read_le(b, body + 24, 2)); // WAVE_FORMAT_EXTENSIBLE: sub-format
            }
        } else if (id == "data") {
            data_pos  = body;
            data_size = std::min(size, b.size() - body); // tolerate streamed WAVs with a bad size
            break;
        }
        pos = body + size + (size & 1);
    }

    const bool pcm16 = format == 1 && bits == 16;
    const bool f32   = format == 3 && bits == 32;
    if (channels <= 0 || audio.sample_rate <= 0 || data_pos == 0 || !(pcm16 || f32)) {
        throw std::runtime_error("unsupported WAV: need 16-bit PCM or 32-bit float");
    }

    const size_t frame    = size_t(channels) * (bits / 8);
    const size_t n_frames = data_size / frame;
    audio.samples.resize(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        float sum = 0.0f;
        for (int c = 0; c < channels; ++c) {
            const size_t p = data_pos + i * frame + size_t(c) * (bits / 8);
            if (pcm16) {
                sum += float(int16_t(read_le(b, p, 2))) / 32768.0f;
            } else {
                const uint32_t u = read_le(b, p, 4);
                float f;
                std::memcpy(&f, &u, 4);
                sum += f;
            }
        }
        audio.samples[i] = sum / float(channels);
    }
    return audio;
}

std::string encode_pcm16(const std::vector<float> & samples) {
    std::string out;
    out.reserve(samples.size() * 2);
    for (const float x : samples) {
        write_le(out, uint16_t(to_pcm16(x)), 2);
    }
    return out;
}

std::vector<float> decode_pcm16(const std::string & bytes) {
    if (bytes.size() % 2 != 0) {
        throw std::runtime_error("PCM16 audio has an odd number of bytes (" + std::to_string(bytes.size()) + ")");
    }
    std::vector<float> out(bytes.size() / 2);
    const auto * b = reinterpret_cast<const unsigned char *>(bytes.data());
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = float(int16_t(uint16_t(b[2 * i] | (b[2 * i + 1] << 8)))) / 32768.0f;
    }
    return out;
}

std::string decode_base64(const std::string & text) {
    std::string out;
    out.reserve(text.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (const char c : text) {
        int v;
        if (c >= 'A' && c <= 'Z')      v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62; // '-' and '_': the URL-safe alphabet
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=') break;
        else throw std::runtime_error(std::string("not base64: character '") + c + "'");
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += char((acc >> bits) & 0xff);
        }
    }
    return out;
}

std::string encode_base64(const std::string & bytes) {
    static const char abc[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    uint32_t acc = 0;
    int bits = 0;
    for (const char c : bytes) {
        acc = (acc << 8) | uint32_t(static_cast<unsigned char>(c));
        bits += 8;
        while (bits >= 6) {
            bits -= 6;
            out += abc[(acc >> bits) & 63];
        }
    }
    if (bits > 0) out += abc[(acc << (6 - bits)) & 63];
    while (out.size() % 4 != 0) out += '=';
    return out;
}

std::string encode_wav(const std::vector<float> & samples, int sample_rate) {
    constexpr auto max_size = std::numeric_limits<uint32_t>::max();
    if (sample_rate <= 0 || samples.size() > (max_size - 36) / 2) {
        throw std::invalid_argument("invalid PCM size or sample rate");
    }
    const auto data_bytes = uint32_t(samples.size() * 2);

    std::string out = "RIFF";
    write_le(out, 36 + data_bytes, 4);
    out += "WAVEfmt ";
    write_le(out, 16, 4);                        // fmt chunk size
    write_le(out, 1, 2);                         // PCM
    write_le(out, 1, 2);                         // mono
    write_le(out, uint32_t(sample_rate), 4);
    write_le(out, uint32_t(sample_rate) * 2, 4); // byte rate
    write_le(out, 2, 2);                         // block align
    write_le(out, 16, 2);                        // bits per sample
    out += "data";
    write_le(out, data_bytes, 4);
    out += encode_pcm16(samples);
    return out;
}

} // namespace vwedjat
