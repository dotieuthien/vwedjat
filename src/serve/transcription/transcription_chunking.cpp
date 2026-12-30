// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.

#include "serve/transcription/transcription_chunking.hpp"

#include "serve/api/protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace vwedjat::serve {

namespace {

// Peak amplitude below -60 dBFS means a chunk holds no speech at all; decoding one
// anyway can free-run into hallucinated text.
constexpr float kSilentChunkPeak = 1e-3f;

std::string seconds(double s) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", s);
    return buf;
}

// Sample index to cut at, within [search_start, search_end]: the middle of the window
// of the lowest mean square (the first one on a tie).
int64_t find_split_point(const std::vector<float> & w, int64_t search_start, int64_t search_end, int64_t window) {
    const int64_t n_windows = (search_end - search_start) / window;
    if (n_windows < 1) return search_end;
    int64_t quietest = 0;
    double  lowest   = 0;
    for (int64_t k = 0; k < n_windows; ++k) {
        double energy = 0;
        for (int64_t i = search_start + k * window; i < search_start + (k + 1) * window; ++i) {
            energy += double(w[size_t(i)]) * w[size_t(i)];
        }
        energy /= double(window);
        if (k == 0 || energy < lowest) {
            lowest   = energy;
            quietest = k;
        }
    }
    return search_start + quietest * window + window / 2;
}

// Scripts that write without spaces between words. Everything else (Latin, Cyrillic,
// Hangul, Arabic, ...) takes a space at a seam. A table, because Unicode has no
// word-spacing property.
bool is_spaced_script(uint32_t cp) {
    static const uint32_t unspaced[][2] = {
        {0x0E00, 0x0EFF},   // Thai, Lao
        {0x1000, 0x109F},   // Myanmar
        {0x1780, 0x17FF},   // Khmer
        {0x2E80, 0x303F},   // CJK radicals, Kangxi, CJK symbols and punctuation
        {0x3040, 0x30FF},   // Hiragana, Katakana
        {0x3400, 0x9FFF},   // CJK unified ideographs (+ extension A)
        {0xF900, 0xFAFF},   // CJK compatibility ideographs
        {0xFF00, 0xFFEF},   // fullwidth and halfwidth forms
        {0x20000, 0x2FA1F}, // CJK unified ideographs extensions B..F
    };
    for (const auto & r : unspaced) {
        if (cp >= r[0] && cp <= r[1]) return false;
    }
    return true;
}

// the code point of the UTF-8 sequence at s[i] (U+FFFD when malformed)
uint32_t decode_at(const std::string & s, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int      len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
    uint32_t cp  = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
    if (len == 0 || i + size_t(len) > s.size()) return 0xFFFD;
    for (int k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + size_t(k)]) & 0x3F);
    return cp;
}

uint32_t last_code_point(const std::string & s) {
    size_t i = s.size() - 1;
    while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) --i;
    return decode_at(s, i);
}

std::string strip(const std::string & s) {
    const char * ws    = " \t\n\r\f\v";
    const size_t first = s.find_first_not_of(ws);
    if (first == std::string::npos) return "";
    return s.substr(first, s.find_last_not_of(ws) - first + 1);
}

} // namespace

void validate_audio_chunking(const AudioChunking & c) {
    if (!(c.max_audio_clip_s > 0)) {
        throw std::invalid_argument("audio_chunking.max_audio_clip_s must be > 0, got " + seconds(c.max_audio_clip_s));
    }
    if (c.max_total_audio_s < 0 || (c.max_total_audio_s > 0 && c.max_total_audio_s < c.max_audio_clip_s)) {
        throw std::invalid_argument("audio_chunking.max_total_audio_s=" + seconds(c.max_total_audio_s) +
                                    " must be 0 (no limit) or at least max_audio_clip_s=" + seconds(c.max_audio_clip_s));
    }
    if (c.max_concurrent_chunks < 1) {
        throw std::invalid_argument("audio_chunking.max_concurrent_chunks must be >= 1, got " +
                                    std::to_string(c.max_concurrent_chunks));
    }
    if (c.min_tail_s < 0 || c.min_tail_s > c.max_audio_clip_s) {
        throw std::invalid_argument("audio_chunking.min_tail_s=" + seconds(c.min_tail_s) + " must be within 0 .. " +
                                    seconds(c.max_audio_clip_s));
    }
}

bool needs_chunking(double duration_s, const AudioChunking & config) {
    return config.enabled && duration_s > config.max_audio_clip_s;
}

void check_total_duration(double duration_s, const AudioChunking & config) {
    if (config.max_total_audio_s <= 0 || duration_s <= config.max_total_audio_s) return;
    char buf[128];
    std::snprintf(buf, sizeof buf, "transcription accepts audio up to %g seconds, got %.3f seconds",
                  config.max_total_audio_s, duration_s);
    throw ProtocolError(buf, "file", "audio_too_long");
}

std::vector<ChunkSpan> split_at_quiet_points(const std::vector<float> & waveform, int sample_rate,
                                             int64_t max_chunk_samples, double min_tail_s, double search_window_s,
                                             int64_t energy_window) {
    if (search_window_s < 0) throw std::invalid_argument("search_window_s must not be negative");
    if (energy_window < 1) throw std::invalid_argument("energy_window must be at least 1");
    const int64_t total = int64_t(waveform.size());
    std::vector<ChunkSpan> spans;
    if (total <= 0) return spans;
    const int64_t chunk = std::max<int64_t>(max_chunk_samples, 1);
    if (total <= chunk) return {ChunkSpan{0, total}};

    const int64_t search   = std::max<int64_t>(int64_t(search_window_s * sample_rate), 0);
    const int64_t min_tail = int64_t(min_tail_s * sample_rate);
    for (int64_t start = 0; start < total;) {
        if (total - start <= chunk) {
            spans.push_back({start, total});
            break;
        }
        const int64_t boundary = start + chunk;
        // never search past the boundary (the chunk would be too long), nor back to start
        int64_t cut = find_split_point(waveform, std::max(boundary - search, start + 1), boundary, energy_window);
        const int64_t tail = total - cut;
        if (0 < tail && tail < min_tail && min_tail <= chunk) {
            // a too short last chunk: cut earlier, which keeps every chunk within the limit
            cut = std::max(total - min_tail, start + 1);
        }
        spans.push_back({start, cut});
        start = cut;
    }
    return spans;
}

std::vector<ChunkSpan> plan_audio_chunks(const std::vector<float> & waveform, int sample_rate,
                                         const AudioChunking & config) {
    const int64_t chunk = std::max<int64_t>(int64_t(config.max_audio_clip_s * sample_rate), 1);
    if (int64_t(waveform.size()) <= chunk) return {};
    std::vector<ChunkSpan> spans = split_at_quiet_points(waveform, sample_rate, chunk, config.min_tail_s);
    for (ChunkSpan & s : spans) {
        float peak = 0;
        for (int64_t i = s.start; i < s.end; ++i) peak = std::max(peak, std::fabs(waveform[size_t(i)]));
        s.has_speech = peak >= kSilentChunkPeak;
    }
    return spans;
}

std::string append_transcript_part(std::string & transcript, const std::string & part) {
    const std::string stripped = strip(part);
    if (stripped.empty()) return "";
    std::string added;
    if (!transcript.empty() && is_spaced_script(last_code_point(transcript)) && is_spaced_script(decode_at(stripped, 0))) {
        added = " ";
    }
    added += stripped;
    transcript += added;
    return added;
}

std::string join_transcript_parts(const std::vector<std::string> & parts) {
    std::string out;
    for (const std::string & p : parts) append_transcript_part(out, p);
    return out;
}

} // namespace vwedjat::serve
