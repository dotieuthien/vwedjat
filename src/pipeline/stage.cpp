#include "pipeline/stage.hpp"

#include "pipeline/coordinator.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <utility>

namespace vwedjat {

namespace {
constexpr size_t kMaxAbortedIds = 4096;
}

Stage::Stage(const StageConfig & config, std::unique_ptr<ModelRunner> model_runner, std::unique_ptr<Scheduler> scheduler,
             Coordinator & coordinator, const std::string & model_name)
    : config_(config),
      model_name_(model_name),
      scheduler_(std::move(scheduler)),
      model_runner_(std::move(model_runner)),
      coordinator_(coordinator),
      batch_latency_(metrics::histogram("vwedjat_stage_batch_latency_seconds", "Time of one run_batch of a stage",
                                        {{"model", model_name}, {"stage", config.name}})),
      batch_size_(metrics::histogram("vwedjat_stage_batch_size", "Requests in one batch of a stage",
                                     {{"model", model_name}, {"stage", config.name}}, metrics::size_buckets())),
      busy_(metrics::counter("vwedjat_stage_busy_seconds_total", "Time a stage spent in run_batch",
                             {{"model", model_name}, {"stage", config.name}})),
      running_reqs_(metrics::gauge("vwedjat_stage_running_reqs", "Requests holding a slot of a stage",
                                   {{"model", model_name}, {"stage", config.name}})),
      queue_reqs_(metrics::gauge("vwedjat_stage_queue_reqs", "Requests waiting for a slot of a stage",
                                 {{"model", model_name}, {"stage", config.name}})) {
    metrics::gauge("vwedjat_stage_max_slots", "Slots (request states) of a stage",
                   {{"model", model_name}, {"stage", config.name}}).set(config.params.max_slots);
}

Stage::~Stage() {
    stop();
}

void Stage::start() {
    if (running_.exchange(true)) {
        return;
    }
    thread_ = std::thread([this] { event_loop(); });
}

void Stage::stop() {
    if (!running_.exchange(false)) {
        return;
    }
    inbox_.close();
    thread_.join();
}

void Stage::event_loop() {
    metrics::set_thread_labels(model_name_, config_.name);
    trace::set_thread_name(model_name_ + "/" + config_.name);

    bool busy = false;            // something changed last iteration: don't sleep
    Clock::duration wait{};       // the scheduler holds a batch back for more input this long
    while (running_) {
        std::vector<IncomingMessage> messages = busy                         ? inbox_.get_all(/*block =*/ false)
                                              : wait > Clock::duration::zero() ? inbox_.get_all_for(wait)
                                                                             : inbox_.get_all(/*block =*/ true);
        if (!running_) {
            break;
        }

        busy  = process_input_requests(messages);
        busy |= admit_waiting();

        ScheduleBatch batch;
        if (scheduler_->next_batch(batch, &wait)) {
            run_batch(batch);
            busy = true;
        }

        busy |= retire_done();
        busy |= admit_waiting(); // slots freed by retired requests

        running_reqs_.set(double(scheduler_->n_active()));
        queue_reqs_.set(double(waiting_queue_.size()));
    }
}

bool Stage::process_input_requests(std::vector<IncomingMessage> & messages) {
    bool changed = false;
    for (IncomingMessage & msg : messages) {
        const std::string & rid = msg.request_id;
        changed = true;

        if (msg.type == IncomingMessage::Type::Abort) {
            if (aborted_.insert(rid).second) {
                aborted_order_.push_back(rid);
                if (aborted_order_.size() > kMaxAbortedIds) {
                    aborted_.erase(aborted_order_.front());
                    aborted_order_.pop_front();
                }
            }
            waiting_queue_.erase(std::remove_if(waiting_queue_.begin(), waiting_queue_.end(),
                                                [&](const auto & w) { return w.first == rid; }),
                                 waiting_queue_.end());
            auto it = id_of_.find(rid);
            if (it != id_of_.end()) {
                scheduler_->cancel(it->second); // retired at the next commit / retire_done
            }
            continue;
        }
        if (aborted_.count(rid)) {
            continue; // input that was on its way when the request was aborted
        }

        const bool done = msg.type == IncomingMessage::Type::StreamDone;
        auto it = id_of_.find(rid);
        if (it != id_of_.end()) {
            const int64_t n_units = msg.data.n_units();
            input_[it->second].append(std::move(msg.data));
            scheduler_->push_input(it->second, n_units, done);
            continue;
        }
        // a new request (or more input for one that waits for a slot)
        auto w = std::find_if(waiting_queue_.begin(), waiting_queue_.end(),
                              [&](const auto & e) { return e.first == rid; });
        if (w == waiting_queue_.end()) {
            waiting_queue_.push_back({rid, {}});
            w = waiting_queue_.end() - 1;
        }
        w->second.data.append(std::move(msg.data));
        w->second.done = w->second.done || done;
        if (msg.context) w->second.context = std::move(msg.context);
    }
    return changed;
}

bool Stage::admit_waiting() {
    bool admitted = false;
    while (!waiting_queue_.empty()) {
        const RequestId id = scheduler_->submit();
        if (id < 0) {
            break; // every slot is taken; retried after requests retire
        }
        auto & [rid, w] = waiting_queue_.front();
        id_of_[rid]      = id;
        request_of_[id]  = rid;
        input_[id]       = std::move(w.data);
        if (w.context) context_[id] = std::move(w.context);
        scheduler_->push_input(id, input_[id].n_units(), w.done);
        waiting_queue_.pop_front();
        admitted = true;
    }
    return admitted;
}

void Stage::run_batch(ScheduleBatch & batch) {
    // Prefill items consume their input in order; Decode items take none
    static const RequestContext no_context;
    std::vector<StagePayload> inputs;
    for (BatchItem & item : batch.items) {
        inputs.push_back(item.phase == Phase::Prefill ? input_[item.id].take_front(item.n_units) : StagePayload{});
        const auto found = context_.find(item.id);
        const RequestContext & context = found == context_.end() ? no_context : *found->second;
        item.params  = &context.params;
        item.speaker = context.speaker.get();
    }

    const auto start = std::chrono::steady_clock::now();
    struct Timer { // also when run_batch throws
        Stage & stage;
        const ScheduleBatch & batch;
        std::chrono::steady_clock::time_point start;
        ~Timer() {
            const auto end = std::chrono::steady_clock::now();
            const double s = std::chrono::duration<double>(end - start).count();
            stage.batch_latency_.observe(s);
            stage.batch_size_.observe(double(batch.items.size()));
            stage.busy_.inc(s);
            if (trace::enabled()) {
                trace::event("batch", "stage", start, end,
                             "{\"requests\":" + std::to_string(batch.items.size()) +
                             ",\"units\":" + std::to_string(batch.n_units()) + "}");
            }
        }
    } timer{*this, batch, start};

    try {
        for (ModelRunnerOutput & out : model_runner_->run_batch(batch, inputs)) {
            if (out.error) { // this request only
                scheduler_->cancel(out.id);
                fail(request_of_.at(out.id), out.error->what(), ErrorKind::BadRequest, out.error->param);
                continue;
            }
            if (out.finished) {
                scheduler_->finish(out.id); // applied at commit
            }
            if (!out.data.empty() || out.audio_done > 0) {
                route(out.id, std::move(out.data), false, out.audio_done);
            }
        }
    } catch (const std::exception & e) {
        // only the requests of this batch fail; the Coordinator aborts them everywhere
        const ErrorKind kind = dynamic_cast<const NotImplemented *>(&e) ? ErrorKind::NotImplemented : ErrorKind::Internal;
        for (const BatchItem & item : batch.items) {
            scheduler_->cancel(item.id);
            fail(request_of_.at(item.id), name() + ": " + e.what(), kind);
        }
    }
    scheduler_->commit(batch);
}

bool Stage::retire_done() {
    bool any = false;
    for (const Request & req : scheduler_->pop_done()) {
        if (!req.cancelled) {
            route(req.id, {}, true);
        }
        const std::string rid = request_of_.at(req.id);
        request_of_.erase(req.id);
        id_of_.erase(rid);
        input_.erase(req.id);
        context_.erase(req.id);
        any = true;
    }
    return any;
}

void Stage::route(RequestId id, StagePayload data, bool done, int64_t audio_done) {
    const std::string & request_id = request_of_.at(id);
    if (next_) {
        const auto found = context_.find(id);
        const std::shared_ptr<const RequestContext> context = found == context_.end() ? nullptr : found->second;
        if (!data.empty()) {
            next_->submit({request_id, IncomingMessage::Type::StreamChunk, std::move(data), context});
        }
        if (done) {
            next_->submit({request_id, IncomingMessage::Type::StreamDone, {}, context});
        }
        return;
    }
    if (!data.empty() || audio_done > 0) { // progress counts without output too: silence gives no text
        coordinator_.handle_stream({request_id, name(), std::move(data), audio_done});
    }
    if (done) {
        coordinator_.handle_completion({request_id, name(), true, ""});
    }
}

void Stage::fail(const std::string & request_id, const std::string & error, ErrorKind kind, const std::string & param) {
    coordinator_.handle_completion({request_id, name(), false, error, kind, param});
}

} // namespace vwedjat
