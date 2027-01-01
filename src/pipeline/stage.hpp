#pragma once

// One stage (sglang_omni/pipeline/stage/runtime.py): an inbox, a scheduler, a
// ModelRunner, and a thread running the event loop:
//
//     while (running) {
//         messages = inbox.get_all(block = idle);   // sleeps only when there is nothing to do, or
//                                                   // as long as the scheduler waits for more input
//         process_input_requests(messages);         // new requests, input chunks, aborts
//         if (scheduler.next_batch(batch)) {        // the stage's scheduler picks the batch
//             outputs = model_runner.run_batch(batch, inputs);
//             route(outputs);                       // next stage's inbox, or the Coordinator
//             scheduler.commit(batch);
//         }
//     }
//
// The loop never waits on IO: other threads only put messages into the inbox, and
// routing is a direct put into the next stage's inbox.

#include <vwedjat/config.hpp>
#include <vwedjat/model_runner.hpp>
#include <vwedjat/scheduler.hpp>

#include "pipeline/messages.hpp"

#include <vwedjat/metrics.hpp>

#include <atomic>
#include <deque>
#include <map>
#include <set>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace vwedjat {

class Coordinator;

class Stage {
public:
    Stage(const StageConfig & config, std::unique_ptr<ModelRunner> model_runner, std::unique_ptr<Scheduler> scheduler,
          Coordinator & coordinator, const std::string & model_name);
    ~Stage(); // stop()

    const std::string & name() const { return config_.name; }
    void set_next(Stage * next) { next_ = next; }

    void start();
    void stop();

    // any thread: from the Coordinator or the previous stage
    void submit(IncomingMessage msg) { inbox_.put(std::move(msg)); }

private:
    void event_loop();
    bool process_input_requests(std::vector<IncomingMessage> & messages);
    bool admit_waiting();
    void run_batch(ScheduleBatch & batch);
    bool retire_done();

    // output of a request: to the next stage, or to the Coordinator when terminal
    void route(RequestId id, StagePayload data, bool done, int64_t audio_done = 0);
    void fail(const std::string & request_id, const std::string & error, ErrorKind kind, const std::string & param = "");

    struct Waiting { // no free slot yet
        StagePayload                          data;
        bool                                  done = false;
        std::shared_ptr<const RequestContext> context;
    };

    StageConfig                    config_;
    std::string                    model_name_;
    std::unique_ptr<Scheduler>     scheduler_;
    std::unique_ptr<ModelRunner>   model_runner_;
    Coordinator &                  coordinator_;
    Stage *                        next_ = nullptr;

    MessageQueue<IncomingMessage>  inbox_;
    std::atomic<bool>              running_{false};
    std::thread                    thread_;

    // stage thread only
    std::map<std::string, RequestId> id_of_;      // request id -> scheduler id
    std::map<RequestId, std::string> request_of_; // scheduler id -> request id
    std::map<RequestId, StagePayload> input_;     // received, not scheduled yet
    std::map<RequestId, std::shared_ptr<const RequestContext>> context_; // of the requests that have any
    std::deque<std::pair<std::string, Waiting>> waiting_queue_; // arrival order

    // vwedjat_stage_* series of this stage
    metrics::Histogram & batch_latency_;
    metrics::Histogram & batch_size_;
    metrics::Counter &   busy_;
    metrics::Gauge &     running_reqs_;
    metrics::Gauge &     queue_reqs_;

    // aborted request ids, so input that was already on its way is dropped
    std::set<std::string>   aborted_;
    std::deque<std::string> aborted_order_;
};

} // namespace vwedjat
