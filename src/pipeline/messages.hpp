#pragma once

// Messages between the Coordinator and the stages (sglang_omni/proto/messages.py,
// sglang_omni/scheduling/message.py). Everything is in-process: a message is a
// struct put into a queue, never serialized.

#include <vwedjat/proto.hpp>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace vwedjat {

// What stays the same over a request and every stage may read.
struct RequestContext {
    RequestParams                           params;
    std::shared_ptr<const SpeakerReference> speaker;
};

// Into a stage's inbox, from the Coordinator or the previous stage.
struct IncomingMessage {
    enum class Type {
        NewRequest,  // first input of a request (data may be empty)
        StreamChunk, // more input
        StreamDone,  // no more input
        Abort,
    };
    std::string  request_id;
    Type         type;
    StagePayload data;
    // The request's parameters and speaker; null when it has neither. The Coordinator sends them with a
    // NewRequest and a stage with all it routes, so that a stage has them with the first
    // message of the request it gets.
    std::shared_ptr<const RequestContext> context = nullptr;
};

// From the terminal stage to the Coordinator: a chunk of output.
struct StreamMessage {
    std::string  request_id;
    std::string  from_stage;
    StagePayload data;
    int64_t      audio_done = 0; // ModelRunnerOutput::audio_done
};

// From the terminal stage (or a failing stage) to the Coordinator: the request ended.
struct CompleteMessage {
    std::string request_id;
    std::string from_stage;
    bool        success = true;
    std::string error;
    ErrorKind   error_kind = ErrorKind::None;
    std::string error_param = ""; // BadRequest::param
};

// Unbounded multi-producer queue with one consumer (a stage thread).
template <typename T>
class MessageQueue {
public:
    void put(T msg) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            items_.push_back(std::move(msg));
        }
        cv_.notify_one();
    }

    // everything queued; when `block`, first waits until there is something or close()
    std::vector<T> get_all(bool block) {
        std::unique_lock<std::mutex> lock(mu_);
        if (block) {
            cv_.wait(lock, [this] { return !items_.empty() || closed_; });
        }
        return drain();
    }

    // everything queued, after waiting up to `timeout` for something or close()
    template <class Rep, class Period>
    std::vector<T> get_all_for(std::chrono::duration<Rep, Period> timeout) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait_for(lock, timeout, [this] { return !items_.empty() || closed_; });
        return drain();
    }

    void close() { // wakes the consumer for good
        {
            std::lock_guard<std::mutex> lock(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

private:
    std::vector<T> drain() { // with mu_ held
        std::vector<T> out(std::make_move_iterator(items_.begin()), std::make_move_iterator(items_.end()));
        items_.clear();
        return out;
    }

    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<T>           items_;
    bool                    closed_ = false;
};

} // namespace vwedjat
