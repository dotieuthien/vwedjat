#include <vwedjat/client.hpp>

#include "pipeline/coordinator.hpp"

#include <utility>

namespace vwedjat {

Client::Client(PipelineRunner & runner) : runner_(runner) {}

const Model & Client::model() const {
    return runner_.model();
}

std::string Client::submit(OmniRequest request) {
    model().check_request(request);
    return runner_.coordinator().submit(std::move(request), /*input_done =*/ true);
}

std::string Client::open_session(OmniRequest request) {
    model().check_request(request);
    return runner_.coordinator().submit(std::move(request), /*input_done =*/ false);
}

void Client::append_session(const std::string & request_id, StagePayload chunk) {
    runner_.coordinator().append(request_id, std::move(chunk), false);
}

void Client::close_session(const std::string & request_id) {
    runner_.coordinator().append(request_id, {}, true);
}

StreamItem Client::recv(const std::string & request_id) {
    return runner_.coordinator().recv(request_id);
}

bool Client::abort(const std::string & request_id) {
    return runner_.coordinator().abort(request_id);
}

std::optional<RequestState> Client::get_status(const std::string & request_id) {
    return runner_.coordinator().get_status(request_id);
}

} // namespace vwedjat
