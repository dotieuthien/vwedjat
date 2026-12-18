// The request lifecycle every stage shares: slots, input, phases, commit. Which
// requests run together is the BatchPolicy's choice.

#include <vwedjat/batch_policy.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/scheduler.hpp>

#include "scheduling/omni_policy.hpp"
#include "scheduling/session_policy.hpp"
#include "scheduling/simple_policy.hpp"
#include "scheduling/streaming_vocoder_policy.hpp"

#include <set>
#include <stdexcept>
#include <string>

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

std::unique_ptr<BatchPolicy> make_batch_policy(SchedulerKind kind, const SchedulerParams & params) {
    switch (kind) {
        case SchedulerKind::Simple:           return std::make_unique<SimplePolicy>(params);
        case SchedulerKind::Session:          return std::make_unique<SessionPolicy>(params);
        case SchedulerKind::Omni:             return std::make_unique<OmniPolicy>(params);
        case SchedulerKind::StreamingVocoder: return std::make_unique<StreamingVocoderPolicy>(params);
    }
    throw std::invalid_argument("unknown scheduler kind");
}

std::unique_ptr<BatchPolicy> stage_batch_policy(const Model & model, const StageConfig & stage) {
    std::unique_ptr<BatchPolicy> policy = model.create_batch_policy(stage);
    return policy ? std::move(policy) : make_batch_policy(stage.scheduler, stage.params);
}

std::unique_ptr<Scheduler> make_scheduler(SchedulerKind kind, const SchedulerParams & params) {
    return std::make_unique<Scheduler>(params, make_batch_policy(kind, params));
}

int64_t ScheduleBatch::n_units() const {
    int64_t n = 0;
    for (const auto & item : items) {
        n += item.n_units;
    }
    return n;
}

Scheduler::Scheduler(const SchedulerParams & params, std::unique_ptr<BatchPolicy> policy)
    : params_(params), policy_(std::move(policy)) {
    if (!policy_) {
        throw std::invalid_argument("Scheduler: no batch policy");
    }
    if (params.max_slots <= 0 || params.max_batch_seqs <= 0 || params.max_batch_units < 0 ||
        params.chunk <= 0 || params.first_chunk < 0 || params.prefill_chunk <= 0) {
        throw std::invalid_argument("invalid SchedulerParams");
    }
    for (int slot = params.max_slots - 1; slot >= 0; --slot) {
        free_slots_.push_back(slot);
    }
}

Scheduler::~Scheduler() = default;

RequestId Scheduler::submit(Clock::time_point now) {
    if (free_slots_.empty()) {
        return -1;
    }
    Request req;
    req.id          = next_id_++;
    req.slot        = free_slots_.back();
    req.ready_since = now;
    free_slots_.pop_back();
    requests_.emplace(req.id, req);
    return req.id;
}

bool Scheduler::push_input(RequestId id, int64_t n_units, bool close, Clock::time_point now) {
    auto it = requests_.find(id);
    if (it == requests_.end() || n_units < 0 || it->second.input_closed) {
        return false;
    }
    it->second.n_pending   += n_units;
    it->second.input_closed = close;
    if (!it->second.busy) {
        it->second.ready_since = now;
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

bool Scheduler::next_batch(ScheduleBatch & out, Clock::duration * wait, Clock::time_point now) {
    out.items.clear();
    if (wait) *wait = Clock::duration::zero();

    std::vector<const Request *> ready;
    for (const auto & kv : requests_) {
        if (!kv.second.busy) {
            ready.push_back(&kv.second);
        }
    }
    const Clock::duration hold = policy_->select(ready, now, out);

    // a policy a model writes must not break the bookkeeping: check what it picked
    std::set<RequestId> seen;
    for (const BatchItem & item : out.items) {
        const auto it = requests_.find(item.id);
        const std::string what = std::string("BatchPolicy '") + policy_->name() + "': request " + std::to_string(item.id);
        if (it == requests_.end() || it->second.busy) throw std::logic_error(what + " is not ready");
        if (!seen.insert(item.id).second) throw std::logic_error(what + " is in the batch twice");
        if (item.slot != it->second.slot || item.phase != it->second.phase) {
            throw std::logic_error(what + ": slot or phase differs from the request's");
        }
        if (item.n_units <= 0 || (item.phase == Phase::Prefill && item.n_units > it->second.n_pending)) {
            throw std::logic_error(what + ": " + std::to_string(item.n_units) + " units, " +
                                   std::to_string(it->second.n_pending) + " pending");
        }
    }

    for (const auto & item : out.items) {
        Request & req = requests_.at(item.id);
        req.busy      = true;
        req.last_step = step_;
    }
    step_++;
    if (wait && out.empty() && hold > Clock::duration::zero()) *wait = hold;
    return !out.empty();
}

void Scheduler::commit(const ScheduleBatch & batch, Clock::time_point now) {
    for (const auto & item : batch.items) {
        auto it = requests_.find(item.id);
        if (it == requests_.end() || !it->second.busy) {
            continue;
        }
        Request & req = it->second;
        req.busy        = false;
        req.ready_since = now;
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
        if (policy_->decodes()) {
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
