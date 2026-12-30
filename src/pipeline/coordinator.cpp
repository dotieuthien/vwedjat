#include "pipeline/coordinator.hpp"

#include "pipeline/stage.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace vwedjat {

namespace {

bool ended(RequestState state) {
    return state == RequestState::Completed || state == RequestState::Failed || state == RequestState::Aborted;
}

} // namespace

Coordinator::Metrics::Metrics(const std::string & model)
    : requests(metrics::counter("vwedjat_num_requests_total", "Requests received", {{"model", model}})),
      failed(metrics::counter("vwedjat_num_failed_requests_total", "Requests that ended with an error", {{"model", model}})),
      aborted(metrics::counter("vwedjat_num_aborted_requests_total", "Requests aborted by the client", {{"model", model}})),
      active(metrics::gauge("vwedjat_num_active_requests", "Requests in the pipeline", {{"model", model}})),
      e2e(metrics::histogram("vwedjat_e2e_request_latency_seconds", "From submit to the last output", {{"model", model}})),
      first_output(metrics::histogram("vwedjat_time_to_first_output_seconds",
                                      "From submit to the first output (text for ASR, audio for TTS)", {{"model", model}})),
      final_output(metrics::histogram("vwedjat_final_latency_seconds",
                                      "From the end of the input to the last output", {{"model", model}})),
      audio_in(metrics::counter("vwedjat_audio_input_seconds_total", "Seconds of audio received", {{"model", model}})),
      audio_out(metrics::counter("vwedjat_audio_output_seconds_total", "Seconds of audio produced", {{"model", model}})),
      text_in(metrics::counter("vwedjat_text_input_bytes_total", "Bytes of text received", {{"model", model}})),
      text_out(metrics::counter("vwedjat_text_output_bytes_total", "Bytes of text produced", {{"model", model}})),
      audio_processed(metrics::counter("vwedjat_audio_processed_seconds_total",
                                       "Seconds of input audio through the whole pipeline", {{"model", model}})),
      audio_dropped(metrics::counter("vwedjat_audio_dropped_seconds_total",
                                     "Seconds of input audio received by requests that failed or were aborted before it was processed",
                                     {{"model", model}})),
      audio_backlog(metrics::gauge("vwedjat_audio_backlog_seconds",
                                   "Seconds of input audio received and not through the pipeline yet", {{"model", model}})) {}

Coordinator::Coordinator(const Model & model)
    : model_(model), sample_rate_(model.sample_rate() > 0 ? double(model.sample_rate()) : 1.0), metrics_(model.arch()) {}

void Coordinator::count_input(RequestInfo & info, const StagePayload & data, bool input_done) {
    metrics_.audio_in.inc(double(data.pcm.size()) / sample_rate_);
    metrics_.audio_backlog.inc(double(data.pcm.size()) / sample_rate_);
    info.audio_received += int64_t(data.pcm.size());
    metrics_.text_in.inc(double(data.text.size()));
    if (input_done && !info.input_done) {
        info.input_done   = true;
        info.input_closed = Clock::now();
    }
}

bool Coordinator::count_audio_done(RequestInfo & info, int64_t done) {
    done = std::min(done, info.audio_received);
    if (done <= info.audio_done) return false;
    const double seconds = double(done - info.audio_done) / sample_rate_;
    metrics_.audio_processed.inc(seconds);
    metrics_.audio_backlog.dec(seconds);
    info.audio_done = done;
    return true;
}

void Coordinator::count_end(RequestInfo & info, RequestState state) {
    metrics_.active.dec();
    if (state == RequestState::Completed) {
        count_audio_done(info, info.audio_received); // a request that completed left no audio behind
    } else {
        const double rest = double(info.audio_received - info.audio_done) / sample_rate_;
        metrics_.audio_dropped.inc(rest);
        metrics_.audio_backlog.dec(rest);
        info.audio_received = info.audio_done;
    }
    if (state == RequestState::Failed)  metrics_.failed.inc();
    if (state == RequestState::Aborted) metrics_.aborted.inc();
    if (state != RequestState::Completed) return;
    const auto now = Clock::now();
    metrics_.e2e.observe(std::chrono::duration<double>(now - info.submitted).count());
    if (info.input_done) metrics_.final_output.observe(std::chrono::duration<double>(now - info.input_closed).count());
}

void Coordinator::register_stage(Stage * stage) {
    std::lock_guard<std::mutex> lock(mu_);
    stages_.push_back(stage);
}

std::string Coordinator::submit(OmniRequest request, bool input_done) {
    // refused here, the request fails alone: a runner that throws fails its whole batch
    for (const auto & [name, value] : request.params) {
        const std::string why = model_.check_param(name, value);
        if (!why.empty()) throw std::runtime_error(std::string(model_.arch()) + ": parameter '" + name + "': " + why);
    }
    std::lock_guard<std::mutex> lock(mu_);
    const std::string id = "req-" + std::to_string(next_id_++);
    auto info       = std::make_shared<RequestInfo>();
    info->state     = RequestState::Running;
    info->submitted = Clock::now();
    info->report_progress = request.report_progress;
    requests_[id] = info;
    metrics_.requests.inc();
    metrics_.active.inc();
    count_input(*info, request.inputs, input_done);

    // the stages hand the parameters on with the request's output
    std::shared_ptr<const RequestParams> params;
    if (!request.params.empty()) {
        params = std::make_shared<const RequestParams>(std::move(request.params));
    }
    Stage * entry = stages_.front();
    entry->submit({id, IncomingMessage::Type::NewRequest, std::move(request.inputs), params});
    if (input_done) {
        entry->submit({id, IncomingMessage::Type::StreamDone, {}, params});
    }
    return id;
}

void Coordinator::append(const std::string & request_id, StagePayload chunk, bool input_done) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = requests_.find(request_id);
    if (it == requests_.end() || ended(it->second->state)) {
        return;
    }
    count_input(*it->second, chunk, input_done);
    Stage * entry = stages_.front();
    if (!chunk.empty()) {
        entry->submit({request_id, IncomingMessage::Type::StreamChunk, std::move(chunk)});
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
    end(*it->second, request_id, RequestState::Aborted, "aborted", ErrorKind::Aborted);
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
    RequestInfo & info = *it->second;
    if (!info.has_output && !msg.data.empty()) {
        info.has_output = true;
        metrics_.first_output.observe(std::chrono::duration<double>(Clock::now() - info.submitted).count());
    }
    metrics_.audio_out.inc(double(msg.data.pcm.size()) / sample_rate_);
    metrics_.text_out.inc(double(msg.data.text.size()));
    const bool progressed = count_audio_done(info, msg.audio_done);
    if (msg.data.empty() && !(progressed && info.report_progress)) {
        return; // progress nobody waits for
    }
    info.items.push_back({msg.data, false, "", ErrorKind::None, info.report_progress ? info.audio_done : -1});
    info.cv.notify_all();
}

void Coordinator::handle_completion(const CompleteMessage & msg) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = requests_.find(msg.request_id);
    if (it == requests_.end() || ended(it->second->state)) {
        return;
    }
    if (msg.success) {
        it->second->state = RequestState::Completed;
        count_end(*it->second, RequestState::Completed);
        it->second->items.push_back({{}, true, "", ErrorKind::None,
                                     it->second->report_progress ? it->second->audio_done : -1});
        it->second->cv.notify_all();
    } else {
        end(*it->second, msg.request_id, RequestState::Failed, msg.error, msg.error_kind);
    }
}

void Coordinator::fail_pending_requests(const std::string & error) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & [id, info] : requests_) {
        if (!ended(info->state)) {
            end(*info, id, RequestState::Failed, error, ErrorKind::Aborted);
        }
    }
}

void Coordinator::end(RequestInfo & info, const std::string & request_id, RequestState state, const std::string & error,
                      ErrorKind kind) {
    info.state = state;
    count_end(info, state);
    info.items.push_back({{}, true, error, kind});
    info.cv.notify_all();
    for (Stage * stage : stages_) {
        stage->submit({request_id, IncomingMessage::Type::Abort, {}});
    }
}

} // namespace vwedjat
