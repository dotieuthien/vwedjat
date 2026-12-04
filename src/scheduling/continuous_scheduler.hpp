#pragma once

#include <vwedjat/scheduler.hpp>

namespace vwedjat {

// TTS autoregressive LLM (CosyVoice3), continuous batching like llama-server.
//
// - every decoding request generates one token per step, so audio keeps flowing
// - the remaining budget goes to prefill (text prompts), at most prefill_chunk
//   tokens per request per step, so a long prompt cannot stall decoding
// - a request decodes until the model calls finish() (end-of-speech token)
class ContinuousScheduler : public Scheduler {
public:
    using Scheduler::Scheduler;

    SchedulerKind kind() const override { return SchedulerKind::Continuous; }

protected:
    void select(const std::vector<const Request *> & candidates, Batch & out) const override;
    bool generates() const override { return true; }
};

} // namespace vwedjat
