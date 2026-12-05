#include "pipeline/stage.hpp"

#include "pipeline/coordinator.hpp"

#include <algorithm>
#include <exception>

namespace vwedjat {

namespace {
constexpr size_t kMaxAbortedIds = 4096;
}

Stage::Stage(const StageConfig & config, std::unique_ptr<ModelRunner> model_runner, Coordinator & coordinator)
    : config_(config),
      scheduler_(make_scheduler(config.scheduler, config.params)),
      model_runner_(std::move(model_runner)),
      coordinator_(coordinator) {}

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
    bool busy = false; // something changed last iteration: don't sleep
    while (running_) {
        std::vector<IncomingMessage> messages = inbox_.get_all(/*block =*/ !busy);
        if (!running_) {
            break;
        }

        busy  = process_input_requests(messages);
        busy |= admit_waiting();

        ScheduleBatch batch;
        if (scheduler_->next_batch(batch)) {
            run_batch(batch);
            busy = true;
        }

        busy |= retire_done();
        busy |= admit_waiting(); // slots freed by retired requests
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
            input_[it->second].append(msg.data);
            scheduler_->push_input(it->second, msg.data.n_units(), done);
            continue;
        }
        // a new request (or more input for one that waits for a slot)
        auto w = std::find_if(waiting_queue_.begin(), waiting_queue_.end(),
                              [&](const auto & e) { return e.first == rid; });
        if (w == waiting_queue_.end()) {
            waiting_queue_.push_back({rid, {}});
            w = waiting_queue_.end() - 1;
        }
        w->second.data.append(msg.data);
        w->second.done = w->second.done || done;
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
        scheduler_->push_input(id, input_[id].n_units(), w.done);
        waiting_queue_.pop_front();
        admitted = true;
    }
    return admitted;
}

void Stage::run_batch(const ScheduleBatch & batch) {
    // Prefill items consume their input in order; Decode items take none
    std::vector<StagePayload> inputs;
    for (const BatchItem & item : batch.items) {
        inputs.push_back(item.phase == Phase::Prefill ? input_[item.id].take_front(item.n_units) : StagePayload{});
    }

    try {
        for (ModelRunnerOutput & out : model_runner_->run_batch(batch, inputs)) {
            if (out.finished) {
                scheduler_->finish(out.id); // applied at commit
            }
            if (!out.data.empty()) {
                route(request_of_.at(out.id), out.data, false);
            }
        }
    } catch (const std::exception & e) {
        // only the requests of this batch fail; the Coordinator aborts them everywhere
        for (const BatchItem & item : batch.items) {
            scheduler_->cancel(item.id);
            fail(request_of_.at(item.id), name() + ": " + e.what());
        }
    }
    scheduler_->commit(batch);
}

bool Stage::retire_done() {
    bool any = false;
    for (const Request & req : scheduler_->pop_done()) {
        const std::string rid = request_of_.at(req.id);
        request_of_.erase(req.id);
        id_of_.erase(rid);
        input_.erase(req.id);
        if (!req.cancelled) {
            route(rid, {}, true);
        }
        any = true;
    }
    return any;
}

void Stage::route(const std::string & request_id, const StagePayload & data, bool done) {
    if (next_) {
        if (!data.empty()) {
            next_->submit({request_id, IncomingMessage::Type::StreamChunk, data});
        }
        if (done) {
            next_->submit({request_id, IncomingMessage::Type::StreamDone, {}});
        }
        return;
    }
    if (!data.empty()) {
        coordinator_.handle_stream({request_id, name(), data});
    }
    if (done) {
        coordinator_.handle_completion({request_id, name(), true, ""});
    }
}

void Stage::fail(const std::string & request_id, const std::string & error) {
    coordinator_.handle_completion({request_id, name(), false, error});
}

} // namespace vwedjat
