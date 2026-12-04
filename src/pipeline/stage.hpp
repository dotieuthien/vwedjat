#pragma once

#include <vwedjat/pipeline.hpp>

#include <functional>
#include <map>
#include <memory>

namespace vwedjat {

// One stage: a scheduler, the model's runner, and a link to the next stage.
// Maps sessions to this stage's request ids; holds input for sessions that wait for a slot.
class Stage {
public:
    // called for what the last stage produces: (session, units, done)
    using Sink = std::function<void(SessionId, int64_t, bool)>;

    Stage(const StageSpec & spec, std::unique_ptr<StageRunner> runner);

    const std::string & name() const { return spec_.name; }
    void set_next(Stage * next) { next_ = next; }

    // input from the previous stage, or from the user for the first stage
    void push(SessionId session, int64_t n_units, bool close);

    // run one batch; false when nothing was runnable
    bool step(const Sink & sink);

private:
    void admit_waiting();
    void emit(SessionId session, int64_t n_units, bool done, const Sink & sink);

    struct Waiting {
        int64_t n_units = 0;
        bool    closed  = false;
    };

    StageSpec                    spec_;
    std::unique_ptr<Scheduler>   sched_;
    std::unique_ptr<StageRunner> runner_;
    Stage *                      next_ = nullptr;

    std::map<SessionId, RequestId> request_of_;
    std::map<RequestId, SessionId> session_of_;
    std::map<SessionId, Waiting>   waiting_; // no free slot yet
};

} // namespace vwedjat
