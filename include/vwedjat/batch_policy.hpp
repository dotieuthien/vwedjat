#pragma once

// How a stage forms its batches: which ready requests run together, how many units
// each, and how long to wait for more. The Scheduler (scheduler.hpp) keeps the
// requests and calls its policy from the stage's thread; the policy only chooses.
//
// A model picks a default policy per stage with StageConfig::scheduler, or brings its
// own through Model::create_batch_policy(), e.g. to wait a few milliseconds for a
// fuller batch, to group requests by shape, or to cap the batch at the sizes a graph
// was captured for. A shape the policy cannot see in a Request (it depends on state
// the runner keeps) is grouped by the runner instead, inside run_batch():
//
//     class MyPolicy : public BatchPolicy {
//         const char * name() const override { return "my_model"; }
//         Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
//                                ScheduleBatch & out) override {
//             ...                          // add items to `out`
//             return {};                   // or, with `out` empty: how long to wait for more
//         }
//     };

#include <vwedjat/scheduler.hpp>

#include <memory>
#include <vector>

namespace vwedjat {

class Model;
struct StageConfig;

class BatchPolicy {
public:
    virtual ~BatchPolicy() = default;

    // shown in `inspect`, /model_info and the server log
    virtual const char * name() const = 0;

    // whether a request goes on to Phase::Decode once its input is consumed (it ends otherwise)
    virtual bool decodes() const { return false; }

    // Fill `out` from `ready`: the requests that are not in a running batch, by id
    // (arrival order); at most one item per request, Prefill items no longer than the
    // request's n_pending. To hold back for more input, leave `out` empty and return
    // how long to wait at most; the stage calls again by then, or earlier when input
    // arrives. Otherwise return zero.
    virtual Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                                   ScheduleBatch & out) = 0;
};

// The default policy of each SchedulerKind (src/scheduling/).
std::unique_ptr<BatchPolicy> make_batch_policy(SchedulerKind kind, const SchedulerParams & params);

// The policy a stage of `model` runs: the model's own (Model::create_batch_policy),
// else the default of stage.scheduler.
std::unique_ptr<BatchPolicy> stage_batch_policy(const Model & model, const StageConfig & stage);

} // namespace vwedjat
