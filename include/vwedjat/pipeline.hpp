#pragma once

// Pipeline runtime (sglang_omni/pipeline/): a Coordinator plus one Stage per
// StageConfig, each running its scheduler's event loop on its own thread.
//
//     Client ──► Coordinator ──► Stage[entry] ──► Stage ──► ... ──► Stage[terminal] ──► Coordinator ──► Client
//                                 scheduler thread  scheduler thread       scheduler thread
//
// All stages live in this process; a stage hands its output straight to the next
// stage's inbox (sglang-omni's same-process LOCAL_OBJECT path).

#include <vwedjat/config.hpp>
#include <vwedjat/model.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vwedjat {

class Coordinator;
class Stage;

// Limits set for every stage of a model's pipeline from the command line: --asr.engine.*
// for ASR models, --tts.engine.* for TTS models (sglang-omni's per-stage engine flags,
// one level up). An unset value keeps each stage's own, from Model::pipeline_config().
// They size the stages only; the server's admission (--max-running-requests) is separate.
struct EngineArgs {
    std::optional<int> max_slots;      // SchedulerParams::max_slots: requests holding a state at once
    std::optional<int> max_batch_size; // SchedulerParams::max_batch_size: items per batch

    bool empty() const { return !max_slots && !max_batch_size; }
};

struct TaskEngineArgs {
    EngineArgs asr, tts, s2s;

    const EngineArgs & of(Task task) const {
        switch (task) {
        case Task::ASR: return asr;
        case Task::TTS: return tts;
        case Task::S2S: return s2s;
        }
        return asr; // not reached
    }
};

// true for a dotted flag ("--a.b..."), the --<task>.engine.<key> family, which
// set_engine_arg() then parses or refuses
bool is_engine_flag(const std::string & flag);
// Sets one --<task>.engine.<key> VALUE; std::invalid_argument for an unknown task or key,
// or a value that is not a positive integer.
void set_engine_arg(TaskEngineArgs & args, const std::string & flag, const std::string & value);
// std::invalid_argument naming the flags given for a task that none of the models has
void check_engine_args(const TaskEngineArgs & args, const std::vector<Task> & tasks);

// The model's pipeline with the engine args of its task applied to every stage.
PipelineConfig resolve_pipeline_config(const Model & model, const TaskEngineArgs & args = {});
// "max_slots 64, max_batch_size 16, max_batch_units 4096", for logs and `inspect`
std::string describe_limits(const SchedulerParams & params);

class PipelineRunner {
public:
    // builds the stages of resolve_pipeline_config(); the model must outlive the runner
    explicit PipelineRunner(const Model & model, const TaskEngineArgs & args = {});
    ~PipelineRunner(); // stop()

    PipelineRunner(const PipelineRunner &) = delete;
    PipelineRunner & operator=(const PipelineRunner &) = delete;

    void start(); // one scheduler thread per stage
    void stop();  // pending requests end with an error

    const Model &          model()  const { return model_; }
    const PipelineConfig & config() const { return config_; }
    Coordinator &          coordinator()  { return *coordinator_; }

private:
    const Model &                       model_;
    PipelineConfig                      config_;
    std::unique_ptr<Coordinator>        coordinator_;
    std::vector<std::unique_ptr<Stage>> stages_;
    bool                                running_ = false;
};

} // namespace vwedjat
