#pragma once

#include <vwedjat/scheduler.hpp>

namespace vwedjat {

// Cheap one-shot work (text normalization, tokenization, reference audio features).
//
// - a request is ready once its input is closed
// - whole requests in arrival order, until the batch is full
class FifoScheduler : public Scheduler {
public:
    using Scheduler::Scheduler;

    SchedulerKind kind() const override { return SchedulerKind::Fifo; }

protected:
    void select(const std::vector<const Request *> & candidates, Batch & out) const override;
};

} // namespace vwedjat
