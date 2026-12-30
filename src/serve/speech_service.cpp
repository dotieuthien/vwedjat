#include "serve/speech_service.hpp"

#include "serve/audio.hpp"
#include "serve/sha256.hpp"

#include <algorithm>
#include <exception>
#include <utility>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

// The recording in a "data:audio/wav;base64,..." URL. No other URL and no path is read: to
// fetch one for a client would let it reach into the server's network and files.
std::shared_ptr<const SpeakerReference> inline_reference(const CreateSpeechRequest & body, int sample_rate) {
    const size_t comma = body.ref_audio.find(',');
    const std::string head = body.ref_audio.substr(0, comma == std::string::npos ? 0 : comma);
    if (head != "data:audio/wav;base64" && head != "data:audio/x-wav;base64" && head != "data:audio/wave;base64") {
        throw ProtocolError("'ref_audio' must be a WAV as a data URL: data:audio/wav;base64,...", "ref_audio", "invalid_audio");
    }
    std::string wav;
    try {
        wav = decode_base64(body.ref_audio.substr(comma + 1));
    } catch (const std::exception & e) {
        throw ProtocolError(e.what(), "ref_audio", "invalid_audio");
    }
    return std::make_shared<const SpeakerReference>(
        SpeakerReference{decode_reference(wav, sample_rate, "ref_audio"), body.ref_text,
                         // sent again, it is the same speaker to the model's cache
                         "sha256:" + sha256_hex(sha256_hex(wav) + body.ref_text)});
}

} // namespace

SpeechService::SpeechService(std::vector<ServedModel> & models, std::unique_ptr<SpeakerSampleStore> voices)
    : models_(models), voices_(std::move(voices)) {}

SpeechService::GenerateRequest SpeechService::build_generate_request(CreateSpeechRequest & body) const {
    ServedModel & m = pick_speech_model(body.model);
    const int           model_rate = int(m.model->sample_rate());
    const SpeechSupport support    = m.model->speech_support();

    OmniRequest request;
    if (body.resolve(m.name, support, model_rate, uploaded_voices())) {
        request.speaker = resolve_uploaded_voice_reference(body.voice, model_rate);
    } else if (!body.ref_audio.empty()) {
        request.speaker = inline_reference(body, model_rate);
    }
    body.check_speaker(m.name, support, request.speaker.get());
    request.inputs.text = std::move(body.input);
    request.params      = std::move(body.params);
    return {&m, std::move(request)};
}

json SpeechService::list_voices(const std::string & model) const {
    const ServedModel & m = pick_speech_model(model);
    return voice_list(m.name, m.model->speech_support(), uploaded_voices());
}

json SpeechService::upload_voice(UploadedVoice voice, const std::string & wav) {
    check_uploads();
    const std::string name = ascii_lower(voice.name);
    bool clones = false;
    for (const ServedModel & m : models_) {
        if (!m.model->capabilities().speech) continue;
        const SpeechSupport support = m.model->speech_support();
        clones = clones || support.voice_cloning;
        // a voice of a model's own comes first, so an upload of that name could not be asked for
        if (std::any_of(support.voices.begin(), support.voices.end(), [&](const std::string & v) { return ascii_lower(v) == name; })) {
            throw ProtocolError(m.name + " has a voice '" + voice.name + "' of its own", "name", "voice_exists", 409);
        }
    }
    if (!clones) throw ProtocolError("no model that clones voices is loaded", nullptr, "model_not_found", 404);

    decode_reference(wav, 24000, "audio_sample"); // refused now rather than when it is used; any rate will do
    voice = voices_->upload(std::move(voice), wav);
    return {{"object", "audio.voice"}, {"id", voice.name}, {"name", voice.name}, {"type", "audio_sample"}, {"created_at", voice.created_at}};
}

json SpeechService::delete_voice(const std::string & id) {
    check_uploads();
    if (!voices_->remove(id)) throw ProtocolError("there is no uploaded voice '" + id + "'", "id", "voice_not_found", 404);
    return {{"id", id}, {"object", "audio.voice.deleted"}, {"deleted", true}};
}

void SpeechService::check_uploads() const {
    if (!voices_) throw ProtocolError("this server keeps no voices: it was started without --voices-dir", nullptr, "uploads_disabled", 403);
}

ServedModel & SpeechService::pick_speech_model(const std::string & name) const {
    ServedModel * m = pick_model(models_, &ModelCapabilities::speech, name);
    if (!m) throw ProtocolError("no model that speaks text is loaded", "model", "model_not_found", 404);
    return *m;
}

std::vector<UploadedVoice> SpeechService::uploaded_voices() const {
    return voices_ ? voices_->list() : std::vector<UploadedVoice>();
}

std::shared_ptr<const SpeakerReference> SpeechService::resolve_uploaded_voice_reference(const std::string & voice, int sample_rate) const {
    auto speaker = voices_->resolve_reference(voice, sample_rate);
    if (!speaker) throw ProtocolError("the voice '" + voice + "' was deleted", "voice", "voice_not_found"); // since it was listed
    return speaker;
}

} // namespace vwedjat::serve
