// The request lifecycle every stage shares: slots, input, phases, commit. Which
// requests run together is select()'s choice, in the subclasses.

#include <vwedjat/model.hpp>
#include <vwedjat/scheduler.hpp>
#include <vwedjat/schedulers.hpp>

#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace vwedjat {

const char * to_string(SchedulerKind kind) {
    switch (kind) {
        case SchedulerKind::Simple:           return "simple";
        case SchedulerKind::StreamingSimple:  return "streaming_simple";
        case SchedulerKind::Session:          return "session";
        case SchedulerKind::Omni:             return "omni";
        case SchedulerKind::StreamingVocoder: return "streaming_vocoder";
    }
    return "unknown";
}

std::unique_ptr<Scheduler> make_scheduler(SchedulerKind kind, const SchedulerParams & params) {
    switch (kind) {
        case SchedulerKind::Simple:           return std::make_unique<SimpleScheduler>(params);
        case SchedulerKind::StreamingSimple:  return std::make_unique<StreamingSimpleScheduler>(params);
        case SchedulerKind::Session:          return std::make_unique<SessionScheduler>(params);
        case SchedulerKind::Omni:             return std::make_unique<OmniScheduler>(params);
        case SchedulerKind::StreamingVocoder: return std::make_unique<StreamingVocoderScheduler>(params);
    }
    throw std::invalid_argument("unknown scheduler kind");
}

namespace {

// whether `s` is the core scheduler of `kind` or derives from it
bool is_kind(const Scheduler & s, SchedulerKind kind) {
    switch (kind) {
        case SchedulerKind::Simple:           return dynamic_cast<const SimpleScheduler *>(&s) != nullptr;
        case SchedulerKind::StreamingSimple:  return dynamic_cast<const StreamingSimpleScheduler *>(&s) != nullptr;
        case SchedulerKind::Session:          return dynamic_cast<const SessionScheduler *>(&s) != nullptr;
        case SchedulerKind::Omni:             return dynamic_cast<const OmniScheduler *>(&s) != nullptr;
        case SchedulerKind::StreamingVocoder: return dynamic_cast<const StreamingVocoderScheduler *>(&s) != nullptr;
    }
    return false;
}

// the first field in which `a` differs from `b`, with both values; empty when none does
std::string params_difference(const SchedulerParams & a, const SchedulerParams & b) {
    const std::pair<const char *, std::pair<int64_t, int64_t>> fields[] = {
        {"max_slots", {a.max_slots, b.max_slots}},
        {"max_batch_size", {a.max_batch_size, b.max_batch_size}},
        {"max_batch_units", {a.max_batch_units, b.max_batch_units}},
        {"chunk", {a.chunk, b.chunk}},
        {"first_chunk", {a.first_chunk, b.first_chunk}},
        {"prefill_chunk", {a.prefill_chunk, b.prefill_chunk}},
    };
    for (const auto & f : fields) {
        if (f.second.first != f.second.second) {
            return std::string(f.first) + " " + std::to_string(f.second.first) + ", the stage's " +
                   std::to_string(f.second.second);
        }
    }
    return "";
}

} // namespace

std::unique_ptr<Scheduler> stage_scheduler(const Model & model, const StageConfig & stage) {
    const std::unique_ptr<Scheduler> core  = make_scheduler(stage.scheduler, stage.params);
    const std::string                where = std::string(model.arch()) + " stage " + stage.name + ": ";
    std::unique_ptr<Scheduler>       own   = model.create_scheduler(stage);
    if (!own) {
        throw std::logic_error(where + "no scheduler of the model's own; Model::create_scheduler must return a "
                               "subclass of " + core->name());
    }
    const std::string name = own->name();
    if (!is_kind(*own, stage.scheduler)) {
        throw std::logic_error(where + "scheduler '" + name + "' does not derive from " + core->name() +
                               ", the core scheduler of the stage");
    }
    const std::string suffix = "_" + stage.name + "_" + core->name();
    if (name.size() <= suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        throw std::logic_error(where + "scheduler '" + name + "' is not named <model>" + suffix);
    }
    // the runner sizes its states by stage.params: a scheduler with more slots would hand
    // out one the runner does not have
    const std::string differs = params_difference(own->params(), stage.params);
    if (!differs.empty()) {
        throw std::logic_error(where + "scheduler '" + name + "' has " + differs + "; build it from stage.params");
    }
    return own;
}

namespace {

template <typename T>
T read_as(const BatchItem & item, SpeechParameter parameter, T otherwise, const char * type) {
    const std::string * value = item.param(to_string(parameter));
    if (!value) return otherwise;
    std::istringstream in(*value);
    in.imbue(std::locale::classic()); // "0.5" whatever the locale of the process
    T out{};
    if (!(in >> out) || in.peek() != std::istringstream::traits_type::eof()) {
        throw std::logic_error(std::string("parameter ") + to_string(parameter) + " is '" + *value + "', read as " + type);
    }
    return out;
}

} // namespace

std::string BatchItem::text(SpeechParameter parameter, const std::string & otherwise) const {
    const std::string * value = param(to_string(parameter));
    return value ? *value : otherwise;
}

double BatchItem::number(SpeechParameter parameter, double otherwise) const {
    return read_as(*this, parameter, otherwise, "a number");
}

int64_t BatchItem::integer(SpeechParameter parameter, int64_t otherwise) const {
    return read_as(*this, parameter, otherwise, "an integer");
}

int64_t ScheduleBatch::n_units() const {
    int64_t n = 0;
    for (const auto & item : items) {
        n += item.n_units;
    }
    return n;
}

Scheduler::Scheduler(const SchedulerParams & params) : params_(params) {
    if (params.max_slots <= 0 || params.max_batch_size <= 0 || params.max_batch_units <= 0 ||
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
    const Clock::duration hold = select(ready, now, out);

    // a scheduler a model writes must not break the bookkeeping: check what it picked
    std::set<RequestId> seen;
    for (const BatchItem & item : out.items) {
        const auto it = requests_.find(item.id);
        const std::string what = std::string("Scheduler '") + name() + "': request " + std::to_string(item.id);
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
        if (decodes()) {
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
