#pragma once

// Global request router of a pipeline (sglang_omni/pipeline/coordinator.py):
// - gives each request an id and sends its input to the entry stage
// - tracks request state: pending, running, completed, failed, aborted
// - receives StreamMessage / CompleteMessage from the stages and queues them for recv()
// - broadcasts aborts to every stage
//
// Thread-safe: client threads call submit / append / recv / abort; stage threads
// call handle_stream / handle_completion.

#include <vwedjat/proto.hpp>

#include "pipeline/messages.hpp"

#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace vwedjat {

class Stage;

class Coordinator {
public:
    void register_stage(Stage * stage); // the first one is the entry stage

    // a new request; more input follows through append() unless input_done
    std::string submit(const OmniRequest & request, bool input_done);
    void        append(const std::string & request_id, const StagePayload & chunk, bool input_done);

    StreamItem recv(const std::string & request_id); // blocks; a request is forgotten after its last item
    bool       abort(const std::string & request_id);
    std::optional<RequestState> get_status(const std::string & request_id);

    // from the stages
    void handle_stream(const StreamMessage & msg);
    void handle_completion(const CompleteMessage & msg);

    void fail_pending_requests(const std::string & error); // e.g. the pipeline stops

private:
    struct RequestInfo {
        RequestState            state = RequestState::Pending;
        std::deque<StreamItem>  items; // not received yet
        std::condition_variable cv;
    };

    // with mu_ held: end the request, abort it in every stage
    void end(RequestInfo & info, const std::string & request_id, RequestState state, const std::string & error);

    std::mutex                                          mu_;
    std::vector<Stage *>                                stages_;
    std::map<std::string, std::shared_ptr<RequestInfo>> requests_;
    uint64_t                                            next_id_ = 0;
};

} // namespace vwedjat
