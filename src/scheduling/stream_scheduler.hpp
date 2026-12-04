#pragma once

#include <vwedjat/scheduler.hpp>

namespace vwedjat {

// ASR streaming (Nemotron cache-aware encoder).
//
// - a stream is ready once a full chunk is buffered, or its last (shorter) chunk is
// - one chunk per stream per step: chunk k+1 needs the cache written by chunk k
// - the stream that waited longest goes first (round-robin), so all streams
//   advance at the same rate
// - only chunks of the same length share a batch, so the encoder graph keeps one shape
class StreamScheduler : public Scheduler {
public:
    using Scheduler::Scheduler;

    SchedulerKind kind() const override { return SchedulerKind::Stream; }

protected:
    void select(const std::vector<const Request *> & candidates, Batch & out) const override;
};

} // namespace vwedjat
