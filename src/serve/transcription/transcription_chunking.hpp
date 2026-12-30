// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Long-audio chunking for POST /v1/audio/transcriptions (sglang_omni/serve/transcription_chunking.py).
// Chunking is opt-in per model (PipelineConfig::audio_chunking). Audio longer than
// max_audio_clip_s is split into non-overlapping chunks, cut at the quietest point
// near each nominal boundary; each chunk is a request of its own, so the engine batches
// them with other requests, and their texts are joined.

#pragma once

#include <vwedjat/config.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace vwedjat::serve {

// Throws std::invalid_argument on a value out of range.
void validate_audio_chunking(const AudioChunking & config);

bool needs_chunking(double duration_s, const AudioChunking & config);

// Throws ProtocolError (HTTP 400) past max_total_audio_s.
void check_total_duration(double duration_s, const AudioChunking & config);

// [start, end) samples of one chunk
struct ChunkSpan {
    int64_t start = 0, end = 0;
    bool    has_speech = true; // peak at or above -60 dBFS; a silent chunk is not decoded
};

// Cuts at the quietest window of energy_window samples within search_window_s before
// each boundary. Every span holds at most max_chunk_samples; the spans tile [0, n).
// min_tail_s > 0 pulls the last cut earlier so that the last span is not shorter.
std::vector<ChunkSpan> split_at_quiet_points(const std::vector<float> & waveform, int sample_rate,
                                             int64_t max_chunk_samples, double min_tail_s = 0,
                                             double search_window_s = 2.0, int64_t energy_window = 1600);

// The chunks of an upload, or none when it fits one.
std::vector<ChunkSpan> plan_audio_chunks(const std::vector<float> & waveform, int sample_rate,
                                         const AudioChunking & config);

// Appends one chunk's text to the transcript so far; returns what was appended. Each part
// is stripped, empty parts are skipped, and a space goes in only between two scripts that
// separate words with spaces ("hello" + "world" -> "hello world", but Chinese joins directly).
std::string append_transcript_part(std::string & transcript, const std::string & part);
std::string join_transcript_parts(const std::vector<std::string> & parts);

} // namespace vwedjat::serve
