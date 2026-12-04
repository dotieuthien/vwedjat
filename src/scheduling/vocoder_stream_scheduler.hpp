#pragma once

#include <vwedjat/scheduler.hpp>

namespace vwedjat {

// Speech tokens -> audio (CosyVoice3 flow matching + HiFi-GAN).
//
// - the first chunk of a request is small (first_chunk) so the user hears audio early;
//   later chunks are bigger (chunk) for throughput
// - a request is ready once its next chunk is buffered, or its closed tail is
// - one chunk per request per step: the vocoder keeps causal state between chunks
// - round-robin across requests, like Stream; lengths may differ (TODO: pad or group)
class VocoderStreamScheduler : public Scheduler {
public:
    using Scheduler::Scheduler;

    SchedulerKind kind() const override { return SchedulerKind::VocoderStream; }

protected:
    void select(const std::vector<const Request *> & candidates, Batch & out) const override;
};

} // namespace vwedjat
