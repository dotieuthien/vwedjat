#pragma once

// Request and payload types shared by every layer (sglang_omni/proto/request.py).

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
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

// The value of a request's parameter, of the type it has in the API.
using ParamValue = std::variant<bool, int64_t, double, std::string>;

enum class ParamType { Boolean, Integer, Number, Text };

// as JSON Schema names it: "boolean", "integer", "number", "string"
const char * to_string(ParamType type);

// Parameters of a request, by name (e.g. "voice", "language").
using RequestParams = std::map<std::string, ParamValue>;

// The parameters of /v1/audio/speech that a model may take (SpeechSupport), besides those of
// its own (SpeechSupport::model_parameters). A model reads both with text(), number(),
// integer() and boolean(), of OmniRequest and of BatchItem. The server passes on any value of
// the type: which ones make sense is the model's to say (Model::check_request).
enum class SpeechParameter {
    Voice,             // text: one of SpeechSupport::voices
    Language,          // text: one of SpeechSupport::languages
    Instructions,      // text: the style of the delivery
    Seed,              // integer
    Temperature,       // number
    TopP,              // number
    TopK,              // integer
    RepetitionPenalty, // number
    MaxNewTokens,      // integer
    Speed,             // number; 1 is the model's normal pace
};

// the name in the API and in RequestParams: "voice", "top_p"
const char * to_string(SpeechParameter parameter);
ParamType    type_of(SpeechParameter parameter);

// Which parameter to read: one of the speech API, or one of the model's own by its name.
struct ParamName {
    ParamName(SpeechParameter parameter) : name(to_string(parameter)) {}
    ParamName(const char * name) : name(name) {}
    ParamName(std::string name) : name(std::move(name)) {}

    std::string name;
};

// A parameter in `params`, or `otherwise` when it is not there. Reading one as what it is
// not (a temperature as an integer) throws std::logic_error; an integer is a number too.
std::string text_param(const RequestParams & params, const ParamName & parameter, const std::string & otherwise = "");
double      number_param(const RequestParams & params, const ParamName & parameter, double otherwise);
int64_t     integer_param(const RequestParams & params, const ParamName & parameter, int64_t otherwise);
bool        boolean_param(const RequestParams & params, const ParamName & parameter, bool otherwise);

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

    // a parameter, as BatchItem has it
    std::string text(const ParamName & parameter, const std::string & otherwise = "") const { return text_param(params, parameter, otherwise); }
    double      number(const ParamName & parameter, double otherwise) const { return number_param(params, parameter, otherwise); }
    int64_t     integer(const ParamName & parameter, int64_t otherwise) const { return integer_param(params, parameter, otherwise); }
    bool        boolean(const ParamName & parameter, bool otherwise) const { return boolean_param(params, parameter, otherwise); }
};

// A request the model cannot serve as it is, for the client to correct (HTTP 400). A model
// throws it from check_request(), or returns it for one item of a batch
// (ModelRunnerOutput::error). The client reads the message: say what is wrong and what the
// model takes, and nothing of the server's.
struct BadRequest : std::runtime_error {
    BadRequest(std::string param, const std::string & message) : std::runtime_error(message), param(std::move(param)) {}

    std::string param; // the field at fault, as the API names it ("top_k"); empty: none
};

enum class RequestState { Pending, Running, Completed, Failed, Aborted };

const char * to_string(RequestState state);

// Why a request failed, for the server's status code
enum class ErrorKind {
    None,
    Aborted,        // Client::abort(), or the pipeline stopped
    BadRequest,     // the model refused it (BadRequest)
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
    std::string  error_param = ""; // BadRequest::param
};

} // namespace vwedjat
