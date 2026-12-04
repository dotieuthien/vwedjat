#pragma once

// A model is served as a pipeline of stages, as in sglang-omni:
//
//   nemotron-asr:  [asr: Stream]
//   cosyvoice3:    [preprocessing: Fifo] -> [llm: Continuous] -> [vocoder: VocoderStream]
//
// Each stage has its own scheduler and a runner (the model code for that stage).
// A session is one user request flowing through every stage; what a stage outputs
// becomes the input of the next one, and the last stage's output goes to the user.
//
// TODO: payloads (PCM, mel, tokens, text) next to the unit counts; one thread per stage.

#include <vwedjat/scheduler.hpp>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

using SessionId = int64_t;

struct StageSpec {
    std::string     name;
    SchedulerKind   scheduler;
    SchedulerParams params;
    std::string     next; // empty = last stage
};

struct PipelineSpec {
    std::vector<StageSpec> stages; // stages[0] receives the user input
};

// What one batch item produced.
struct StageOutput {
    RequestId id;
    int64_t   n_units  = 0;     // handed to the next stage (or to the user)
    bool      finished = false; // e.g. end-of-speech token: the request ends here
};

// Model code for one stage. Models implement these in src/models/<name>/<name>.cpp.
class StageRunner {
public:
    virtual ~StageRunner() = default;
    virtual std::vector<StageOutput> run(const Batch & batch) = 0;
};

class Stage;

class Pipeline {
public:
    Pipeline(const PipelineSpec & spec, std::map<std::string, std::unique_ptr<StageRunner>> runners);
    ~Pipeline();

    SessionId open();
    void      append(SessionId session, int64_t n_units); // user input into the first stage
    void      close (SessionId session);                  // no more input

    bool step(); // one batch per stage, first to last; false when every stage is idle

    struct Status {
        int64_t n_output = 0;     // units the last stage produced so far
        bool    done     = false;
    };
    Status status(SessionId session) const;

    const PipelineSpec & spec() const { return spec_; }

private:
    PipelineSpec                        spec_;
    std::vector<std::unique_ptr<Stage>> stages_;
    std::map<SessionId, Status>         sessions_;
    SessionId                           next_session_ = 0;
};

} // namespace vwedjat
