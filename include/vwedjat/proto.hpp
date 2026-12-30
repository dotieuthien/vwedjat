#pragma once

// Request and payload types shared by every layer (sglang_omni/proto/request.py).

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vwedjat {

// Data flowing between stages. A stage uses one field; one unit = one element of it:
// a PCM sample, a token, a byte of text, or a float of features.
struct StagePayload {
    std::vector<float>   pcm;      // mono samples in [-1, 1]
    std::vector<int32_t> tokens;
    std::string          text;     // UTF-8
    std::vector<float>   features; // frames a model hands from one of its stages to the next
                                   // (e.g. encoder output); their layout is the model's

    int64_t n_units() const { return int64_t(pcm.size() + tokens.size() + text.size() + features.size()); }
    bool    empty()   const { return n_units() == 0; }

    void append(const StagePayload & other);
    void append(StagePayload && other); // takes over the buffers of `other` where this has none
    StagePayload take_front(int64_t n_units); // removes and returns the first n units
};

// Parameters of a request, by name (e.g. "voice", "language").
using RequestParams = std::map<std::string, std::string>;

// What a client submits: the input of the entry stage, plus request parameters that the
// model runners of every stage may read (BatchItem::params).
struct OmniRequest {
    StagePayload  inputs;
    RequestParams params;
    // also hand the client an item each time more of the input audio is through the
    // pipeline, text or not (StreamItem::audio_done)
    bool          report_progress = false;
};

enum class RequestState { Pending, Running, Completed, Failed, Aborted };

const char * to_string(RequestState state);

// Why a request failed, for the server's status code
enum class ErrorKind {
    None,
    Aborted,        // Client::abort(), or the pipeline stopped
    NotImplemented, // the model's code for it is not written yet (NotImplemented)
    Internal,       // any other exception from the model's code
};

// One piece of a request's output, as the client receives it.
struct StreamItem {
    StagePayload data;          // output of the terminal stage
    bool         done = false;  // last item of the request
    std::string  error;         // set when the request failed or was aborted; done is then true
    ErrorKind    error_kind = ErrorKind::None;
    // PCM samples of the request's input audio through the whole pipeline so far; -1 unless
    // the request asked for it (OmniRequest::report_progress)
    int64_t      audio_done = -1;
};

} // namespace vwedjat
