#pragma once

// WAV / PCM encoding for the HTTP API. The engine itself only takes and returns
// mono float PCM (StagePayload::pcm).

#include <string>
#include <vector>

namespace vwedjat {

struct Audio {
    int                sample_rate = 0;
    std::vector<float> samples; // mono, in [-1, 1]
};

// WAV file bytes -> mono float. Reads 16-bit PCM and 32-bit float; channels are averaged.
// Throws std::runtime_error on anything else.
Audio decode_wav(const std::string & bytes);

// mono float -> 16-bit PCM WAV file bytes
std::string encode_wav(const std::vector<float> & samples, int sample_rate);

// The header of a 16-bit PCM WAV sent while its audio is generated: the length is not
// known, so both sizes are 0xFFFFFFFF, which players read as "until the end".
std::string wav_stream_header(int sample_rate);

// mono float -> raw 16-bit little-endian PCM (OpenAI response_format "pcm")
std::string encode_pcm16(const std::vector<float> & samples);

// raw 16-bit little-endian PCM -> mono float. Throws std::runtime_error on an odd byte count.
std::vector<float> decode_pcm16(const std::string & bytes);

// base64 (RFC 4648, padded or not) -> bytes, as the realtime API sends audio.
// Throws std::runtime_error on characters outside the alphabet.
std::string decode_base64(const std::string & text);

// bytes -> base64 (RFC 4648, padded)
std::string encode_base64(const std::string & bytes);

// TODO: resample(const Audio &, int sample_rate) so clients can send any rate

} // namespace vwedjat
