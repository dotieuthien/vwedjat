#pragma once

// What the speech endpoints share, without HTTP (sglang_omni/serve/speech_service.py): turns
// a request into the one the engine takes, and keeps the voices clients upload.
// Thread-safe. Errors throw ProtocolError.

#include "serve/protocol.hpp"
#include "serve/served_model.hpp"
#include "serve/speaker_sample_store.hpp"

#include <memory>
#include <string>
#include <vector>

namespace vwedjat::serve {

class SpeechService {
public:
    // `models` outlives the service. `voices`: null when the server keeps none (no --voices-dir).
    SpeechService(std::vector<ServedModel> & models, std::unique_ptr<SpeakerSampleStore> voices);

    struct GenerateRequest {
        ServedModel * model;
        OmniRequest   request; // for model->client
    };
    // Picks the model, refuses what it does not support and finds the speaker. Moves the
    // text and the parameters out of `body`.
    GenerateRequest build_generate_request(CreateSpeechRequest & body) const;

    // the answers of GET, POST /v1/audio/voices and DELETE /v1/audio/voices/{id}
    nlohmann::json list_voices(const std::string & model) const;
    nlohmann::json upload_voice(UploadedVoice voice, const std::string & wav);
    nlohmann::json delete_voice(const std::string & id);

    void check_uploads() const; // throws when the server keeps no voices

private:
    ServedModel &              pick_speech_model(const std::string & name) const;
    std::vector<UploadedVoice> uploaded_voices() const;
    std::shared_ptr<const SpeakerReference> resolve_uploaded_voice_reference(const std::string & voice, int sample_rate) const;

    std::vector<ServedModel> &          models_;
    std::unique_ptr<SpeakerSampleStore> voices_;
};

} // namespace vwedjat::serve
