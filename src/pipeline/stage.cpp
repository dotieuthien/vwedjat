#include "pipeline/stage.hpp"

namespace vwedjat {

Stage::Stage(const StageSpec & spec, std::unique_ptr<StageRunner> runner)
    : spec_(spec), sched_(make_scheduler(spec.scheduler, spec.params)), runner_(std::move(runner)) {}

void Stage::push(SessionId session, int64_t n_units, bool close) {
    auto it = request_of_.find(session);
    if (it != request_of_.end()) {
        sched_->push_input(it->second, n_units, close);
        return;
    }
    Waiting & w = waiting_[session];
    w.n_units += n_units;
    w.closed   = w.closed || close;
    admit_waiting();
}

void Stage::admit_waiting() {
    for (auto it = waiting_.begin(); it != waiting_.end();) {
        const RequestId id = sched_->submit();
        if (id < 0) {
            return; // every slot is busy; retry after requests finish
        }
        request_of_[it->first] = id;
        session_of_[id]        = it->first;
        sched_->push_input(id, it->second.n_units, it->second.closed);
        it = waiting_.erase(it);
    }
}

void Stage::emit(SessionId session, int64_t n_units, bool done, const Sink & sink) {
    if (next_) {
        next_->push(session, n_units, done);
    } else {
        sink(session, n_units, done);
    }
}

bool Stage::step(const Sink & sink) {
    admit_waiting();

    Batch batch;
    const bool ran = sched_->next_batch(batch);
    if (ran) {
        for (const StageOutput & out : runner_->run(batch)) {
            if (out.finished) {
                sched_->finish(out.id); // applied at commit
            }
            if (out.n_units > 0) {
                emit(session_of_.at(out.id), out.n_units, false, sink);
            }
        }
        sched_->commit(batch);
    }

    // requests that ended here close their input in the next stage
    for (const Request & req : sched_->pop_done()) {
        const SessionId session = session_of_.at(req.id);
        session_of_.erase(req.id);
        request_of_.erase(session);
        if (!req.cancelled) {
            emit(session, 0, true, sink);
        }
    }
    admit_waiting();
    return ran;
}

} // namespace vwedjat
