#pragma once

// Request and response schemas of the OpenAI-compatible API (sglang_omni/serve/protocol.py).
// Parsing validates the request; errors throw ProtocolError, answered with HTTP 400.

#include <vwedjat/model.hpp>

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <string>

namespace vwedjat::serve {

struct ProtocolError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// POST /v1/audio/speech, JSON body
struct CreateSpeechRequest {
    std::string model;
    std::string input;
    std::string voice;                    // TODO: speaker prompt
    std::string response_format = "wav";  // wav | pcm
    bool        stream          = false;  // raw 16-bit PCM chunks while they are generated

    static CreateSpeechRequest from_json(const std::string & body);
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

// GET /v1/models, GET /model_info
nlohmann::json model_card(const Model & model);
nlohmann::json model_info(const Model & model);

// {"error": {"message", "type", "code"}}
nlohmann::json error_response(const std::string & message, int status);

} // namespace vwedjat::serve
