// Builds and runs a pipeline in this process (sglang_omni/pipeline/mp_runner.py,
// with every stage colocated: one thread per stage instead of one process).

#include <vwedjat/pipeline.hpp>

#include "pipeline/coordinator.hpp"
#include "pipeline/stage.hpp"

#include <map>
#include <stdexcept>

namespace vwedjat {

PipelineRunner::PipelineRunner(const Model & model)
    : model_(model), config_(model.pipeline_config()), coordinator_(std::make_unique<Coordinator>()) {
    if (config_.stages.empty()) {
        throw std::invalid_argument(std::string(model.arch()) + ": pipeline has no stages");
    }

    std::map<std::string, Stage *> by_name;
    for (const StageConfig & stage : config_.stages) {
        if (by_name.count(stage.name)) {
            throw std::invalid_argument("duplicate stage " + stage.name);
        }
        stages_.push_back(std::make_unique<Stage>(stage, model.create_model_runner(stage), *coordinator_));
        by_name[stage.name] = stages_.back().get();
        coordinator_->register_stage(stages_.back().get());
    }
    for (size_t i = 0; i < config_.stages.size(); ++i) {
        const std::string & next = config_.stages[i].next;
        if (next.empty()) {
            continue;
        }
        if (!by_name.count(next)) {
            throw std::invalid_argument("stage " + config_.stages[i].name + " points to unknown stage " + next);
        }
        stages_[i]->set_next(by_name[next]);
    }
}

PipelineRunner::~PipelineRunner() {
    stop();
}

void PipelineRunner::start() {
    if (running_) {
        return;
    }
    for (auto & stage : stages_) {
        stage->start();
    }
    running_ = true;
}

void PipelineRunner::stop() {
    if (!running_) {
        return;
    }
    for (auto & stage : stages_) {
        stage->stop();
    }
    coordinator_->fail_pending_requests("pipeline stopped");
    running_ = false;
}

} // namespace vwedjat
