// Bookkeeping shared by every scheduler kind: slots, request lifecycle, commit.

#include <vwedjat/scheduler.hpp>

#include "scheduling/omni_scheduler.hpp"
#include "scheduling/simple_scheduler.hpp"
#include "scheduling/session_scheduler.hpp"
#include "scheduling/streaming_vocoder_scheduler.hpp"

#include <stdexcept>

namespace vwedjat {

const char * to_string(SchedulerKind kind) {
    switch (kind) {
        case SchedulerKind::Simple:           return "simple";
        case SchedulerKind::Session:          return "session";
        case SchedulerKind::Omni:             return "omni";
        case SchedulerKind::StreamingVocoder: return "streaming_vocoder";
    }
    return "unknown";
}

std::unique_ptr<Scheduler> make_scheduler(SchedulerKind kind, const SchedulerParams & params) {
    switch (kind) {
        case SchedulerKind::Simple:           return std::make_unique<SimpleScheduler>(params);
        case SchedulerKind::Session:          return std::make_unique<SessionScheduler>(params);
        case SchedulerKind::Omni:             return std::make_unique<OmniScheduler>(params);
        case SchedulerKind::StreamingVocoder: return std::make_unique<StreamingVocoderScheduler>(params);
    }
    throw std::invalid_argument("unknown scheduler kind");
}

int64_t ScheduleBatch::n_units() const {
    int64_t n = 0;
    for (const auto & item : items) {
        n += item.n_units;
    }
    return n;
}

Scheduler::Scheduler(const SchedulerParams & params) : params_(params) {
    if (params.max_slots <= 0 || params.max_batch_seqs <= 0 || params.max_batch_units <= 0 ||
        params.chunk <= 0 || params.first_chunk < 0 || params.prefill_chunk <= 0) {
        throw std::invalid_argument("invalid SchedulerParams");
    }
    for (int slot = params.max_slots - 1; slot >= 0; --slot) {
        free_slots_.push_back(slot);
    }
}

RequestId Scheduler::submit() {
    if (free_slots_.empty()) {
        return -1;
    }
    Request req;
    req.id   = next_id_++;
    req.slot = free_slots_.back();
    free_slots_.pop_back();
    requests_.emplace(req.id, req);
    return req.id;
}

bool Scheduler::push_input(RequestId id, int64_t n_units, bool close) {
    auto it = requests_.find(id);
    if (it == requests_.end() || n_units < 0 || it->second.input_closed) {
        return false;
    }
    it->second.n_pending   += n_units;
    it->second.input_closed = close;
    if (!it->second.busy) {
        update(it->second);
    }
    return true;
}

bool Scheduler::finish(RequestId id) {
    auto it = requests_.find(id);
    if (it == requests_.end()) {
        return false;
    }
    it->second.finished = true;
    if (!it->second.busy) {
        update(it->second);
    }
    return true;
}

bool Scheduler::cancel(RequestId id) {
    auto it = requests_.find(id);
    if (it == requests_.end()) {
        return false;
    }
    it->second.cancelled = true;
    if (!it->second.busy) {
        update(it->second);
    }
    return true;
}

bool Scheduler::next_batch(ScheduleBatch & out) {
    out.items.clear();

    std::vector<const Request *> candidates;
    for (const auto & kv : requests_) {
        if (!kv.second.busy) {
            candidates.push_back(&kv.second);
        }
    }
    select(candidates, out);

    for (const auto & item : out.items) {
        Request & req = requests_.at(item.id);
        req.busy      = true;
        req.last_step = step_;
    }
    step_++;
    return !out.empty();
}

void Scheduler::commit(const ScheduleBatch & batch) {
    for (const auto & item : batch.items) {
        auto it = requests_.find(item.id);
        if (it == requests_.end() || !it->second.busy) {
            continue;
        }
        Request & req = it->second;
        req.busy = false;
        if (item.phase == Phase::Prefill) {
            req.n_pending -= item.n_units;
            req.n_past    += item.n_units;
        } else {
            req.n_generated += item.n_units;
        }
        update(req);
    }
}

std::vector<Request> Scheduler::pop_done() {
    std::vector<Request> result;
    result.swap(done_);
    return result;
}

const Request * Scheduler::find(RequestId id) const {
    auto it = requests_.find(id);
    return it == requests_.end() ? nullptr : &it->second;
}

void Scheduler::update(Request & req) {
    if (req.phase == Phase::Prefill && req.input_closed && req.n_pending == 0) {
        if (generates()) {
            req.phase = Phase::Decode;
        } else {
            req.finished = true;
        }
    }
    if (req.finished || req.cancelled) {
        const RequestId id = req.id;
        free_slots_.push_back(req.slot);
        done_.push_back(req);
        requests_.erase(id);
    }
}

} // namespace vwedjat
