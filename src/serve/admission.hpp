#pragma once

// Admission of one model's requests (sglang's --max-running-requests and
// --max-queued-requests): up to max_running requests run in the pipeline, up to
// max_queued more wait for one of their places, in arrival order, and the rest are
// refused at once (HTTP 503), so that a client under overload learns it right away
// instead of waiting without end.

#include <vwedjat/config.hpp>
#include <vwedjat/model.hpp>

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>

namespace vwedjat::serve {

class Admission : public std::enable_shared_from_this<Admission> {
public:
    // Throws std::invalid_argument when max_running < 1 or max_queued < 0.
    static std::shared_ptr<Admission> create(int max_running, int max_queued);

    // The admission of a served model. A live conversation (Task::S2S) that waited for
    // a stage's slot would hear nothing while the user talks, so S2S runs at most as
    // many as its stages have slots and queues none.
    static std::shared_ptr<Admission> for_model(const PipelineConfig & config, Task task, int max_running, int max_queued);

    // A place among the running requests, given back when the last copy is dropped;
    // null when max_queued requests already wait. Blocks while the request waits.
    std::shared_ptr<void> enter();

    int max_running() const { return max_running_; }
    int max_queued() const { return max_queued_; }
    int running() const;
    int queued() const;

private:
    Admission(int max_running, int max_queued) : max_running_(max_running), max_queued_(max_queued) {}
    void leave();

    const int               max_running_, max_queued_;
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    int                     running_ = 0;
    uint64_t                next_ticket_ = 0, serving_ = 0; // waiters go in ticket order
};

} // namespace vwedjat::serve
