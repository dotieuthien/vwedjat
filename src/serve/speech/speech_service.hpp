#pragma once

// What the speech endpoints share, without HTTP (sglang_omni/serve/speech_service.py): turns
// a request into the one the engine takes, and keeps the voices clients upload.
// Thread-safe. Errors throw ProtocolError.

#include "serve/api/protocol.hpp"
#include "serve/served_model.hpp"
#include "serve/speech/speaker_sample_store.hpp"

#include <memory>
#include <string>
#include <vector>

namespace vwedjat::serve {

// Throws std::logic_error when what a model says it supports contradicts itself: some
// requests would be refused whatever they ask, or a parameter would not reach it.
void check_speech_support(const std::string & name, const SpeechSupport & support);

class SpeechService {
public:
    // `models` outlives the service. `voices`: null when the server keeps none (no --voices-dir).
    SpeechService(std::vector<ServedModel> & models, std::unique_ptr<SpeakerSampleStore> voices);

    struct GenerateRequest {
        ServedModel * model;
        OmniRequest   request; // for model->client
    };
    // Picks the model, refuses what it does not support and finds the speaker.
    GenerateRequest build_generate_request(const CreateSpeechRequest & body) const;

    // the answers of GET, POST /v1/audio/voices and DELETE /v1/audio/voices/{id}
    nlohmann::json list_voices(const std::string & model) const;
    nlohmann::json upload_voice(const VoiceUpload & upload);
    nlohmann::json delete_voice(const std::string & id);

private:
    ServedModel &              pick_speech_model(const std::string & name) const;
    SpeakerSampleStore &       uploads() const; // throws when the server keeps no voices
    std::vector<UploadedVoice> uploaded_voices() const;

    std::vector<ServedModel> &          models_;
    std::unique_ptr<SpeakerSampleStore> voices_;
};

} // namespace vwedjat::serve
