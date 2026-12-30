#pragma once

// Request and payload types shared by every layer (sglang_omni/proto/request.py).

#include <cstdint>
#include <map>
#include <memory>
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

// The parameters of /v1/audio/speech that a model may take (SpeechSupport). A runner reads
// them with BatchItem::text(), number() and integer().
enum class SpeechParameter {
    Voice,             // text: one of SpeechSupport::voices
    Language,          // text: one of SpeechSupport::languages
    Instructions,      // text: the style of the delivery
    Seed,              // integer, from 0
    Temperature,       // number, 0 to 2
    TopP,              // number, above 0, to 1
    TopK,              // integer, from 1
    RepetitionPenalty, // number, above 0, to 2
    MaxNewTokens,      // integer, from 1
    Speed,             // number, 0.25 to 4; not passed on when it is 1
};

// the name in the API and in RequestParams: "voice", "top_p"
const char * to_string(SpeechParameter parameter);

// A recording of the speaker a request is to sound like (voice cloning).
struct SpeakerReference {
    std::vector<float> pcm;  // mono, at the model's sample rate
    std::string        text; // what the recording says; empty: not known
    // The same id is the same recording and text, so a runner may keep what it computed
    // from it for later requests (core/reference_encoder.hpp). Empty: nothing is kept.
    std::string        id;
};

// What a client submits: the input of the entry stage, plus request parameters that the
// model runners of every stage may read (BatchItem::params).
struct OmniRequest {
    StagePayload  inputs;
    RequestParams params;
    // also hand the client an item each time more of the input audio is through the
    // pipeline, text or not (StreamItem::audio_done)
    bool          report_progress = false;
    // the voice to speak with (BatchItem::speaker); null: a voice of the model's own
    std::shared_ptr<const SpeakerReference> speaker;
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
