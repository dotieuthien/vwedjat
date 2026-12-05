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

class ModelRunner {
public:
    virtual ~ModelRunner() = default;

    // inputs[i] holds the batch.items[i].n_units input units (empty for Decode items).
    // item.pos == 0 marks a new request in item.slot: reset that slot's state.
    // Return one output per item. Throwing fails the requests of the batch;
    // std::logic_error means "not implemented".
    virtual std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch,
                                                     const std::vector<StagePayload> & inputs) = 0;
};

} // namespace vwedjat
