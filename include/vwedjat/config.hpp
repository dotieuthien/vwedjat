#pragma once

// Pipeline configuration (sglang_omni/config/schema.py): the stages of a model,
// how each one batches, and how they connect.
//
//   nemotron-3.5-asr-streaming: features [session] -> encoder [streaming_simple] -> decoder [streaming_simple]
//   cosyvoice-3-tts-streaming:  preprocessing [simple] -> tts_engine [omni] -> vocoder [streaming_vocoder]
//   zipformer-asr-streaming:    asr [session]
//   zipformer-asr-offline:      encoder [simple] -> decoder [simple]
//   moshi-s2s-streaming:        mimi_encoder [session] -> lm [session] -> mimi_decoder [session]

#include <vwedjat/scheduler.hpp>

#include <string>
#include <vector>

namespace vwedjat {

struct StageConfig {
    std::string     name;
    SchedulerKind   scheduler; // core scheduler; Model::create_scheduler returns the stage's, derived from it
    SchedulerParams params;
    std::string     next; // empty = terminal stage, its output goes to the client
};

// Long-audio transcription (vLLM's SpeechToTextConfig, sglang-omni's audio_chunking):
// the server splits an upload longer than max_audio_clip_s into chunks, each a request
// of its own, and joins their texts. A model whose input is whole utterances turns it
// on; the values are the model's, like its stages'.
struct AudioChunking {
    bool   enabled               = false;
    double max_audio_clip_s      = 30;   // longest chunk
    double max_total_audio_s     = 3600; // longer uploads are refused; 0 = no limit
    int    max_concurrent_chunks = 8;    // chunks of one upload in flight at once
    double min_tail_s            = 0.5;  // shortest last chunk worth transcribing
};

struct PipelineConfig {
    std::vector<StageConfig> stages;         // stages[0] is the entry stage
    AudioChunking            audio_chunking{}; // POST /v1/audio/transcriptions
};

} // namespace vwedjat
