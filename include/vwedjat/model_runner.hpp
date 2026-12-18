#pragma once

// Model code for one stage (sglang_omni/model_runner/). The stage's thread takes a
// ScheduleBatch from the scheduler and calls run_batch(); the runner runs the networks.

#include <vwedjat/proto.hpp>
#include <vwedjat/scheduler.hpp>

#include <vector>

namespace vwedjat {

// What one batch item produced.
struct ModelRunnerOutput {
    RequestId    id;
    StagePayload data;             // sent to the next stage (or to the client)
    bool         finished = false; // e.g. end-of-speech token: the request ends at this stage
};

// Which request each slot holds, for a runner that keeps state per slot. The scheduler
// gives a slot to one request at a time and to another once that one has ended.
class SlotRequests {
public:
    // true the first time `id` is seen in `slot`: the slot's state is the previous request's
    bool is_new(int slot, RequestId id) {
        if (size_t(slot) >= ids_.size()) ids_.resize(size_t(slot) + 1, -1);
        if (ids_[size_t(slot)] == id) return false;
        ids_[size_t(slot)] = id;
        return true;
    }

private:
    std::vector<RequestId> ids_;
};

class ModelRunner {
public:
    virtual ~ModelRunner() = default;

    // inputs[i] holds the batch.items[i].n_units input units (empty for Decode items).
    // An item.id that item.slot did not hold before is a new request: reset that slot's
    // state first (SlotRequests). item.pos does not say so: it restarts in Decode.
    // Return one output per item. Throwing fails the requests of the batch;
    // std::logic_error means "not implemented", or a batch the scheduler must not send.
    virtual std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch,
                                                     const std::vector<StagePayload> & inputs) = 0;
};

} // namespace vwedjat
