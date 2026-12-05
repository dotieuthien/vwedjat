#include "pipeline/coordinator.hpp"

#include "pipeline/stage.hpp"

namespace vwedjat {

namespace {

bool ended(RequestState state) {
    return state == RequestState::Completed || state == RequestState::Failed || state == RequestState::Aborted;
}

} // namespace

void Coordinator::register_stage(Stage * stage) {
    std::lock_guard<std::mutex> lock(mu_);
    stages_.push_back(stage);
}

std::string Coordinator::submit(const OmniRequest & request, bool input_done) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::string id = "req-" + std::to_string(next_id_++);
    auto info   = std::make_shared<RequestInfo>();
    info->state = RequestState::Running;
    requests_[id] = info;

    // TODO: request.params for stages that read them (voice, language)
    Stage * entry = stages_.front();
    entry->submit({id, IncomingMessage::Type::NewRequest, request.inputs});
    if (input_done) {
        entry->submit({id, IncomingMessage::Type::StreamDone, {}});
    }
    return id;
}

void Coordinator::append(const std::string & request_id, const StagePayload & chunk, bool input_done) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = requests_.find(request_id);
    if (it == requests_.end() || ended(it->second->state)) {
        return;
    }
    Stage * entry = stages_.front();
    if (!chunk.empty()) {
        entry->submit({request_id, IncomingMessage::Type::StreamChunk, chunk});
    }
    if (input_done) {
        entry->submit({request_id, IncomingMessage::Type::StreamDone, {}});
    }
}

StreamItem Coordinator::recv(const std::string & request_id) {
    std::unique_lock<std::mutex> lock(mu_);
    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return {{}, true, "unknown request " + request_id};
    }
    std::shared_ptr<RequestInfo> info = it->second;
    info->cv.wait(lock, [&] { return !info->items.empty(); });
    StreamItem item = std::move(info->items.front());
    info->items.pop_front();
    if (item.done) {
        requests_.erase(request_id);
    }
    return item;
}

bool Coordinator::abort(const std::string & request_id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = requests_.find(request_id);
    if (it == requests_.end() || ended(it->second->state)) {
        return false;
    }
    end(*it->second, request_id, RequestState::Aborted, "aborted");
    return true;
}

std::optional<RequestState> Coordinator::get_status(const std::string & request_id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = requests_.find(request_id);
    return it == requests_.end() ? std::nullopt : std::optional<RequestState>(it->second->state);
}

void Coordinator::handle_stream(const StreamMessage & msg) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = requests_.find(msg.request_id);
    if (it == requests_.end() || ended(it->second->state)) {
        return; // aborted or failed meanwhile
    }
    it->second->items.push_back({msg.data, false, ""});
    it->second->cv.notify_all();
}

void Coordinator::handle_completion(const CompleteMessage & msg) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = requests_.find(msg.request_id);
    if (it == requests_.end() || ended(it->second->state)) {
        return;
    }
    if (msg.success) {
        it->second->state = RequestState::Completed;
        it->second->items.push_back({{}, true, ""});
        it->second->cv.notify_all();
    } else {
        end(*it->second, msg.request_id, RequestState::Failed, msg.error);
    }
}

void Coordinator::fail_pending_requests(const std::string & error) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & [id, info] : requests_) {
        if (!ended(info->state)) {
            end(*info, id, RequestState::Failed, error);
        }
    }
}

void Coordinator::end(RequestInfo & info, const std::string & request_id, RequestState state, const std::string & error) {
    info.state = state;
    info.items.push_back({{}, true, error});
    info.cv.notify_all();
    for (Stage * stage : stages_) {
        stage->submit({request_id, IncomingMessage::Type::Abort, {}});
    }
}

} // namespace vwedjat
