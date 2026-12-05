#pragma once

// Pipeline configuration (sglang_omni/config/schema.py): the stages of a model,
// the scheduler each one runs, and how they connect.
//
//   nemotron-asr:  asr [session]
//   cosyvoice3:    preprocessing [simple] -> tts_engine [omni] -> vocoder [streaming_vocoder]

#include <vwedjat/scheduler.hpp>

#include <string>
#include <vector>

namespace vwedjat {

struct StageConfig {
    std::string     name;
    SchedulerKind   scheduler;
    SchedulerParams params;
    std::string     next; // empty = terminal stage, its output goes to the client
};

struct PipelineConfig {
    std::vector<StageConfig> stages; // stages[0] is the entry stage
};

} // namespace vwedjat
