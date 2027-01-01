#pragma once

// Model code for one stage (sglang_omni/model_runner/). The stage's thread takes a
// ScheduleBatch from the scheduler and calls run_batch(); the runner runs the networks.

#include <vwedjat/proto.hpp>
#include <vwedjat/scheduler.hpp>

#include <optional>
#include <stdexcept>
#include <vector>

namespace vwedjat {

// Thrown by model code that is not written yet. The request fails as NotImplemented
// (HTTP 501); any other exception fails it as Internal (HTTP 500).
struct NotImplemented : std::logic_error {
    using std::logic_error::logic_error;
};

// What one batch item produced.
struct ModelRunnerOutput {
    RequestId    id;
    StagePayload data;             // sent to the next stage (or to the client)
    bool         finished = false; // e.g. end-of-speech token: the request ends at this stage
    // Terminal stage of a model that takes audio: how many PCM samples of the request's audio are through
    // the whole pipeline once this output is out, counted from its start (0: not said). The
    // Coordinator keeps the largest, never more than it received; a request that completes
    // has all of its audio done whatever its runner said.
    int64_t      audio_done = 0;
    // Set: the model refuses this request, which ends with this error, and `data` is dropped;
    // the rest of the batch goes on. For what only a stage finds out, such as a prompt that is
    // too long once it is tokens. What the request alone tells is for Model::check_request().
    std::optional<BadRequest> error = std::nullopt;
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
    // Return one output per item, with ModelRunnerOutput::error to refuse one request.
    // Throwing fails every request of the batch, whatever the exception; NotImplemented
    // means the code for it is not written yet; another std::logic_error, a batch the
    // scheduler must not send.
    virtual std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch,
                                                     const std::vector<StagePayload> & inputs) = 0;
};

} // namespace vwedjat
