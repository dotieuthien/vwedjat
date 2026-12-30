#pragma once

// Client of a running pipeline (sglang_omni/client/client.py). Thread-safe: the
// server calls it from every HTTP thread.
//
//     PipelineRunner runner(*model);
//     runner.start();
//     Client client(runner);
//
//     std::string id = client.submit(request);              // whole input at once
//
//     std::string live = client.open_session();             // streaming input
//     client.append_session(live, chunk);  ...
//     client.close_session(live);
//     for (StreamItem item = client.recv(id); ; item = client.recv(id)) { ...; if (item.done) break; }

#include <vwedjat/pipeline.hpp>
#include <vwedjat/proto.hpp>

#include <optional>
#include <string>

namespace vwedjat {

class Client {
public:
    explicit Client(PipelineRunner & runner); // the runner must outlive the client

    const Model & model() const;

    // Whole input at once; returns the request id. This and open_session() throw
    // std::runtime_error for a parameter the model does not take (Model::check_param).
    std::string submit(OmniRequest request);

    // input streamed in pieces (e.g. live microphone ASR)
    std::string open_session(OmniRequest request = {});
    void        append_session(const std::string & request_id, StagePayload chunk);
    void        close_session(const std::string & request_id);

    // next output of a request, blocking; the last one has done = true
    StreamItem recv(const std::string & request_id);

    bool abort(const std::string & request_id);
    std::optional<RequestState> get_status(const std::string & request_id);

private:
    PipelineRunner & runner_;
};

} // namespace vwedjat
