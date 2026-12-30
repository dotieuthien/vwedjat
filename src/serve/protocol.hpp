#pragma once

// Request and response schemas of the OpenAI-compatible API (sglang_omni/serve/protocol.py).
// Parsing validates the request; errors throw ProtocolError, answered with its status.

#include <vwedjat/model.hpp>

#include <nlohmann/json.hpp>

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace vwedjat::serve {

struct UploadedVoice;

// An error answered to the client, with OpenAI's error object (error_object()). `code`
// says what went wrong to a program, `param` which field when one is at fault.
//   400 invalid_request   a field is missing or invalid
//   400 invalid_audio     not a WAV file, a format or sample rate the model does not take
//   400 audio_too_long    past the model's limit
//   400 input_too_long    a text is past kMaxSpeechInput
//   400 voice_not_found   the model has no such voice
//   400 unsupported_parameter  the server, or the model, does not have this field
//   403 uploads_disabled  the server keeps no voices (--voices-dir)
//   404 voice_not_found   no uploaded voice to delete
//   404 model_not_found   no loaded model serves this endpoint
//   404 not_found         no such route
//   409 voice_exists      the name of an upload is taken
//   409 too_many_voices   the server keeps no more
//   501 not_implemented   the model's code for it is not written yet
//   500 internal_error    the model failed; the server log has the details
//   503 server_busy       the model's running and queued requests are full (Retry-After)
//   503 request_aborted   the server stopped the request (shutting down)
// and on /v1/realtime, sent as error events: invalid_event, unsupported_event.
struct ProtocolError : std::runtime_error {
    explicit ProtocolError(const std::string & message, const char * param = nullptr,
                           const char * code = "invalid_request", int status = 400)
        : std::runtime_error(message), status(status), code(code), param(param ? param : "") {}

    int         status;
    std::string code;
    std::string param; // empty: none
};

constexpr int kMaxSpeechInput = 4096; // characters (Unicode code points), as OpenAI's

// POST /v1/audio/speech, JSON body. No field is ignored: one that asks for something this
// server or the model does not do is an error, so that a client never gets another voice
// or another setting than it asked for.
struct CreateSpeechRequest {
    std::string model;
    std::string input;
    std::string voice;                    // a string or {"id": string}; empty or "default": the model's default
    std::string response_format = "wav";  // one of audio_formats()
    bool        stream          = false;  // send the audio while it is generated
    bool        sse             = false;  // stream_format "sse": as speech.audio.* events; implies stream
    int         sample_rate     = 0;      // of the audio sent; 0: the model's
    std::string language;                 // BCP 47; empty: the model's choice
    std::string ref_audio;                // the speaker to clone, a base64 data URL; empty: none
    std::string ref_text;                 // what it says
    std::map<std::string, std::string> params; // the fields of SpeechSupport::parameters given, as OmniRequest takes them

    static CreateSpeechRequest from_json(const std::string & body);

    // Refuses what the model does not support, then adds the language and the voice to
    // `params`, unless it is the default, as the model spells them. `name`: the served name,
    // for the messages; `uploaded`: the voices clients uploaded. Returns whether `voice` is
    // one of those.
    bool resolve(const std::string & name, const SpeechSupport & support, int model_rate,
                 const std::vector<UploadedVoice> & uploaded);

    // Refuses a request whose speaker is not what the model needs; null: no recording.
    void check_speaker(const std::string & name, const SpeechSupport & support, const SpeakerReference * speaker) const;
};

// POST /v1/audio/transcriptions, multipart form
struct SpeechToTextForm {
    std::string file;                     // WAV bytes
    std::string model;
    std::string language;                 // TODO: language prompt (Nemotron)
    std::string response_format = "json"; // json | text
    bool        stream          = false;  // SSE: transcript.text.delta ... transcript.text.done

    void validate() const;
};

// A-Z to a-z: names of voices and languages match whatever their case
std::string ascii_lower(std::string text);

// whether `text` is UTF-8 of at most kMaxSpeechInput characters
bool is_text(const std::string & text);

// GET /v1/audio/voices
nlohmann::json voice_list(const std::string & name, const SpeechSupport & support,
                          const std::vector<UploadedVoice> & uploaded);

// GET /v1/models, GET /model_info
nlohmann::json model_card(const std::string & name, const Model & model);
nlohmann::json model_info(const std::string & name, const Model & model, const PipelineConfig & config);

// {"message", "type", "param", "code"}: type is invalid_request_error below status 500 and
// server_error from 500; param is null when no field is at fault
nlohmann::json error_object(const std::string & message, int status, const std::string & code,
                            const std::string & param = "");
nlohmann::json error_object(const ProtocolError & e);
// {"error": error_object(...)}, the body of an HTTP error
nlohmann::json error_response(const std::string & message, int status, const std::string & code,
                              const std::string & param = "");
nlohmann::json error_response(const ProtocolError & e);

} // namespace vwedjat::serve
