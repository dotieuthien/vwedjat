#pragma once

// Global request router of a pipeline (sglang_omni/pipeline/coordinator.py):
// - gives each request an id and sends its input to the entry stage
// - tracks request state: pending, running, completed, failed, aborted
// - receives StreamMessage / CompleteMessage from the stages and queues them for recv()
// - broadcasts aborts to every stage
//
// Thread-safe: client threads call submit / append / recv / abort; stage threads
// call handle_stream / handle_completion.

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/proto.hpp>

#include "pipeline/messages.hpp"

#include <chrono>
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
    explicit Coordinator(const Model & model); // labels the request metrics and checks the parameters: it outlives this

    void register_stage(Stage * stage); // the first one is the entry stage

    // A new request; more input follows through append() unless input_done. Throws
    // std::runtime_error for a parameter the model does not take (Model::check_param).
    std::string submit(OmniRequest request, bool input_done);
    void        append(const std::string & request_id, StagePayload chunk, bool input_done);

    StreamItem recv(const std::string & request_id); // blocks; a request is forgotten after its last item
    bool       abort(const std::string & request_id);
    std::optional<RequestState> get_status(const std::string & request_id);

    // from the stages
    void handle_stream(const StreamMessage & msg);
    void handle_completion(const CompleteMessage & msg);

    void fail_pending_requests(const std::string & error); // e.g. the pipeline stops

private:
    using Clock = std::chrono::steady_clock;

    struct RequestInfo {
        RequestState            state = RequestState::Pending;
        std::deque<StreamItem>  items; // not received yet
        std::condition_variable cv;
        Clock::time_point       submitted;
        Clock::time_point       input_closed;  // valid once input_done
        bool                    input_done = false;
        bool                    has_output = false;
        bool                    report_progress = false; // OmniRequest::report_progress
        int64_t                 audio_received = 0;      // PCM samples of input so far
        int64_t                 audio_done = 0;          // of them, through the whole pipeline
    };

    // vwedjat_* request series of this model
    struct Metrics {
        explicit Metrics(const std::string & model);
        metrics::Counter &   requests, & failed, & aborted;
        metrics::Gauge &     active;
        metrics::Histogram & e2e, & first_output, & final_output;
        metrics::Counter &   audio_in, & audio_out, & text_in, & text_out;
        metrics::Counter &   audio_processed, & audio_dropped;
        metrics::Gauge &     audio_backlog;
    };

    void count_input(RequestInfo & info, const StagePayload & data, bool input_done);
    void count_end(RequestInfo & info, RequestState state); // with the final state set
    // Every sample of input audio is in one place: received = processed + dropped + backlog.
    // `done` more samples of the request are through the pipeline (never past what it
    // received); true when that moved it on.
    bool count_audio_done(RequestInfo & info, int64_t done);

    // with mu_ held: end the request, abort it in every stage
    void end(RequestInfo & info, const std::string & request_id, RequestState state, const std::string & error,
             ErrorKind kind);

    const Model &                                       model_;
    double                                              sample_rate_;
    Metrics                                             metrics_;
    std::mutex                                          mu_;
    std::vector<Stage *>                                stages_;
    std::map<std::string, std::shared_ptr<RequestInfo>> requests_;
    uint64_t                                            next_id_ = 0;
};

} // namespace vwedjat
