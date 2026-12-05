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
#include <vector>

namespace vwedjat {

class Coordinator;
class Stage;

class PipelineRunner {
public:
    explicit PipelineRunner(const Model & model); // builds the stages; the model must outlive the runner
    ~PipelineRunner();                            // stop()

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
