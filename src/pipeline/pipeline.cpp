#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>

#include "pipeline/stage.hpp"

#include <stdexcept>

namespace vwedjat {

Pipeline::Pipeline(const PipelineSpec & spec, std::map<std::string, std::unique_ptr<StageRunner>> runners)
    : spec_(spec) {
    if (spec.stages.empty()) {
        throw std::invalid_argument("pipeline has no stages");
    }

    std::map<std::string, Stage *> by_name;
    for (const StageSpec & s : spec.stages) {
        auto runner = std::move(runners[s.name]);
        if (!runner) {
            throw std::invalid_argument("no runner for stage " + s.name);
        }
        stages_.push_back(std::make_unique<Stage>(s, std::move(runner)));
        by_name[s.name] = stages_.back().get();
    }
    for (size_t i = 0; i < spec.stages.size(); ++i) {
        const std::string & next = spec.stages[i].next;
        if (next.empty()) {
            continue;
        }
        if (!by_name.count(next)) {
            throw std::invalid_argument("stage " + spec.stages[i].name + " points to unknown stage " + next);
        }
        stages_[i]->set_next(by_name[next]);
    }
}

Pipeline::~Pipeline() = default;

SessionId Pipeline::open() {
    const SessionId session = next_session_++;
    sessions_[session] = {};
    return session;
}

void Pipeline::append(SessionId session, int64_t n_units) {
    stages_.front()->push(session, n_units, false);
}

void Pipeline::close(SessionId session) {
    stages_.front()->push(session, 0, true);
}

bool Pipeline::step() {
    const Stage::Sink sink = [this](SessionId session, int64_t n_units, bool done) {
        Status & s = sessions_[session];
        s.n_output += n_units;
        s.done      = s.done || done;
    };
    bool ran = false;
    for (auto & stage : stages_) {
        ran = stage->step(sink) || ran;
    }
    return ran;
}

Pipeline::Status Pipeline::status(SessionId session) const {
    auto it = sessions_.find(session);
    return it == sessions_.end() ? Status{} : it->second;
}

std::unique_ptr<Pipeline> make_pipeline(const Model & model) {
    PipelineSpec spec = model.pipeline();
    std::map<std::string, std::unique_ptr<StageRunner>> runners;
    for (const StageSpec & s : spec.stages) {
        runners[s.name] = model.create_runner(s.name);
    }
    return std::make_unique<Pipeline>(spec, std::move(runners));
}

} // namespace vwedjat
