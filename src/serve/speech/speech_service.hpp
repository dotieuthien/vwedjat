#pragma once

// What the speech endpoints share, without HTTP (sglang_omni/serve/speech_service.py): turns
// a request into the one the engine takes, and lists the voices. Thread-safe. Errors throw
// ProtocolError.

#include "serve/api/protocol.hpp"
#include "serve/served_model.hpp"

#include <string>
#include <vector>

namespace vwedjat::serve {

// Throws std::logic_error when what a model says it supports contradicts itself: some
// requests would be refused whatever they ask, or a parameter would not reach it.
void check_speech_support(const std::string & name, const SpeechSupport & support);

class SpeechService {
public:
    explicit SpeechService(std::vector<ServedModel> & models) : models_(models) {} // `models` outlives the service

    struct GenerateRequest {
        ServedModel * model;
        OmniRequest   request; // for model->client
    };
    // Picks the model, refuses what it does not support and finds the voice.
    GenerateRequest build_generate_request(const CreateSpeechRequest & body) const;

    // the answer of GET /v1/audio/voices
    nlohmann::json list_voices(const std::string & model) const;

private:
    ServedModel & pick_speech_model(const std::string & name) const;

    std::vector<ServedModel> & models_;
};

} // namespace vwedjat::serve
