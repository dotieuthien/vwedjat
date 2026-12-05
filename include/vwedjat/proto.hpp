#pragma once

// Request and payload types shared by every layer (sglang_omni/proto/request.py).

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vwedjat {

// Data flowing between stages. A stage uses one field; one unit = one element of it:
// a PCM sample, a token, or a byte of text.
struct StagePayload {
    std::vector<float>   pcm;    // mono samples in [-1, 1]
    std::vector<int32_t> tokens;
    std::string          text;   // UTF-8

    int64_t n_units() const { return int64_t(pcm.size() + tokens.size() + text.size()); }
    bool    empty()   const { return n_units() == 0; }

    void append(const StagePayload & other);
    StagePayload take_front(int64_t n_units); // removes and returns the first n units
};

// What a client submits: the input of the entry stage, plus request parameters
// (e.g. "voice", "language") that stages may read.
struct OmniRequest {
    StagePayload                       inputs;
    std::map<std::string, std::string> params;
};

enum class RequestState { Pending, Running, Completed, Failed, Aborted };

const char * to_string(RequestState state);

// One piece of a request's output, as the client receives it.
struct StreamItem {
    StagePayload data;          // output of the terminal stage
    bool         done = false;  // last item of the request
    std::string  error;         // set when the request failed or was aborted; done is then true
};

} // namespace vwedjat
