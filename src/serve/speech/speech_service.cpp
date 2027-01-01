#include "serve/speech/speech_service.hpp"

#include "serve/audio/audio.hpp"
#include "serve/audio/resampler.hpp"
#include "serve/speech/sha256.hpp"

#include <algorithm>
#include <exception>
#include <iterator>
#include <set>
#include <stdexcept>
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
    const Audio audio = decode_reference(wav, "ref_audio");
    return std::make_shared<const SpeakerReference>(
        SpeakerReference{resample(audio.samples, audio.sample_rate, sample_rate), body.ref_text,
                         // sent again, it is the same speaker to the model's cache
                         "sha256:" + sha256_hex(sha256_hex(wav) + body.ref_text)});
}

constexpr int kSampleRates[] = {8000, 16000, 24000, 48000}; // and the model's

// The entry of `languages` that serves this one: itself, case ignored, or the language
// without a region ("vi" for "vi-VN"). Null when there is none.
const std::string * find_language(const std::vector<std::string> & languages, const std::string & wanted) {
    const std::string whole = ascii_lower(wanted), bare = whole.substr(0, whole.find('-'));
    for (const std::string & candidate : {whole, bare}) {
        for (const std::string & l : languages) {
            if (ascii_lower(l) == candidate) return &l;
        }
    }
    return nullptr;
}

bool contains(const std::vector<SpeechParameter> & list, const std::string & name) {
    return std::any_of(list.begin(), list.end(), [&](SpeechParameter p) { return name == to_string(p); });
}

ProtocolError unsupported(const std::string & name, const SpeechSupport & support, const std::string & field) {
    std::vector<std::string> takes;
    for (const SpeechParameter p : support.parameters) takes.push_back(to_string(p));
    for (const ModelParameter & p : support.model_parameters) takes.push_back(p.name);
    return ProtocolError(name + " does not support '" + field + "'" + (takes.empty() ? "" : "; it takes " + joined(takes)),
                         field.c_str(), "unsupported_parameter");
}

// The parameters for the model, but the voice, the language as the model spells it.
RequestParams supported_params(const std::string & name, const SpeechSupport & support, const CreateSpeechRequest & body) {
    RequestParams params;
    for (const auto & param : body.params) {
        if (contains(support.parameters, param.first)) {
            params.insert(param);
            continue;
        }
        // the normal pace, which clients send as a default, is what a model without the parameter has
        if (param.first == to_string(SpeechParameter::Speed) && number_param(body.params, SpeechParameter::Speed, 0) == 1.0) continue;
        throw unsupported(name, support, param.first);
    }
    for (const auto & [field, value] : body.model_params) {
        const auto own = std::find_if(support.model_parameters.begin(), support.model_parameters.end(),
                                      [&, &wanted = field](const ModelParameter & p) { return p.name == wanted; });
        if (own == support.model_parameters.end()) throw unsupported(name, support, field);
        params[field] = to_param(field, own->type, value);
    }
    if (!body.language.empty()) {
        if (support.languages.empty()) {
            throw ProtocolError(name + " does not support 'language'", "language", "unsupported_parameter");
        }
        const std::string * found = find_language(support.languages, body.language);
        if (!found) {
            throw ProtocolError(name + " does not speak '" + body.language + "'; it speaks " + joined(support.languages), "language");
        }
        params[to_string(SpeechParameter::Language)] = *found;
    }
    return params;
}

void check_sample_rate(int sample_rate, int model_rate) {
    if (sample_rate == 0 || sample_rate == model_rate ||
        std::find(std::begin(kSampleRates), std::end(kSampleRates), sample_rate) != std::end(kSampleRates)) return;
    std::string rates;
    for (int rate : kSampleRates) rates += std::to_string(rate) + ", ";
    throw ProtocolError("'sample_rate' must be one of " + rates + "or the model's " + std::to_string(model_rate), "sample_rate");
}

// The model's voice of this name, letter case ignored; its default for "" and "default"; null: none.
const std::string * find_voice(const std::vector<std::string> & voices, const std::string & wanted) {
    const std::string name = ascii_lower(wanted);
    for (const std::string & v : voices) {
        if (ascii_lower(v) == name) return &v;
    }
    return (name.empty() || name == "default") && !voices.empty() ? &voices.front() : nullptr;
}

// Refuses a speaker that is not what the model needs; null: no recording.
void check_speaker(const std::string & name, const VoiceCloning & needs, const RequestParams & params, const SpeakerReference * speaker) {
    if (!speaker) {
        if (!needs.speech_reference_required) return;
        throw ProtocolError(name + " has no voice of its own: give a recording in 'ref_audio', or the name of an uploaded 'voice'",
                            "ref_audio");
    }
    if (needs.speech_reference_text_required && speaker->text.empty()) {
        throw ProtocolError(name + " needs to know what the recording says: give 'ref_text' with 'ref_audio', or upload the voice with it",
                            "ref_text");
    }
    if (needs.speech_reference_text_excludes_instructions && !speaker->text.empty() &&
        params.count(to_string(SpeechParameter::Instructions))) {
        throw ProtocolError(name + " takes 'instructions' or the text of a recording, not both", "instructions");
    }
}

} // namespace

void check_speech_support(const std::string & name, const SpeechSupport & support) {
    const auto wrong = [&](const std::string & what) { throw std::logic_error(name + ": speech_support(): " + what); };
    std::set<std::string> voices;
    for (const std::string & v : support.voices) {
        if (v.empty() || !voices.insert(ascii_lower(v)).second) wrong("the voice '" + v + "' is empty or there twice (letter case does not count)");
    }
    for (const SpeechParameter p : support.parameters) {
        if (p == SpeechParameter::Voice)    wrong("list the voices in `voices`, not Voice in `parameters`");
        if (p == SpeechParameter::Language) wrong("list the languages in `languages`, not Language in `parameters`");
    }
    std::set<std::string> own;
    for (const ModelParameter & p : support.model_parameters) {
        if (p.name.empty() || !own.insert(p.name).second) wrong("the parameter '" + p.name + "' is empty or there twice");
        if (is_speech_field(p.name)) wrong("'" + p.name + "' is a field of the API, not a parameter of the model's own");
    }
    if (support.voice_cloning && support.voice_cloning->speech_reference_required && !support.voices.empty()) {
        wrong("speech_reference_required is for a model without voices of its own; it has " + joined(support.voices));
    }
}

SpeechService::SpeechService(std::vector<ServedModel> & models, std::unique_ptr<SpeakerSampleStore> voices)
    : models_(models), voices_(std::move(voices)) {}

SpeechService::GenerateRequest SpeechService::build_generate_request(const CreateSpeechRequest & body) const {
    ServedModel & m = pick_speech_model(body.model);
    const int           model_rate = int(m.model->sample_rate());
    const SpeechSupport support    = m.model->speech_support();

    OmniRequest request;
    request.inputs.text = body.input;
    request.params      = supported_params(m.name, support, body);
    check_sample_rate(body.sample_rate, model_rate);

    if (!body.ref_audio.empty()) {
        if (!support.voice_cloning) {
            throw ProtocolError(m.name + " does not support 'ref_audio': it cannot clone a voice", "ref_audio", "unsupported_parameter");
        }
        request.speaker = inline_reference(body, model_rate);
    } else if (const std::string * voice = find_voice(support.voices, body.voice)) {
        request.params[to_string(SpeechParameter::Voice)] = *voice;
    } else if (!body.voice.empty() && ascii_lower(body.voice) != "default") {
        if (support.voice_cloning && voices_) request.speaker = voices_->resolve_reference(body.voice, model_rate);
        if (!request.speaker) {
            throw ProtocolError(m.name + " has no voice '" + body.voice + "'; " +
                                    (support.voices.empty() ? "it has no named voices" : "it has " + joined(support.voices)) +
                                    (support.voice_cloning && voices_ ? ", and those uploaded (GET /v1/audio/voices)" : ""),
                                "voice", "voice_not_found");
        }
    }
    if (support.voice_cloning) check_speaker(m.name, *support.voice_cloning, request.params, request.speaker.get());
    return {&m, std::move(request)};
}

json SpeechService::list_voices(const std::string & model) const {
    const ServedModel & m = pick_speech_model(model);
    return voice_list(m.name, m.model->speech_support(), uploaded_voices());
}

json SpeechService::upload_voice(const VoiceUpload & upload) {
    SpeakerSampleStore & store = uploads();
    const std::string name = ascii_lower(upload.name);
    bool clones = false;
    for (const ServedModel & m : models_) {
        if (!m.model->capabilities().supports(Capability::Speech)) continue;
        const SpeechSupport support = m.model->speech_support();
        clones = clones || support.voice_cloning.has_value();
        // a voice of a model's own comes first, so an upload of that name could not be asked for
        if (std::any_of(support.voices.begin(), support.voices.end(), [&](const std::string & v) { return ascii_lower(v) == name; })) {
            throw ProtocolError(m.name + " has a voice '" + upload.name + "' of its own", "name", "voice_exists", 409);
        }
    }
    if (!clones) throw ProtocolError("no model that clones voices is loaded", nullptr, "model_not_found", 404);

    const auto [voice, replaced] = store.upload(upload);
    json answer = {{"object", "audio.voice"}, {"id", voice.name}, {"name", voice.name}, {"type", "audio_sample"}, {"created_at", voice.created_at}};
    if (replaced) answer["warning"] = "Voice '" + voice.name + "' overwritten";
    return answer;
}

json SpeechService::delete_voice(const std::string & id) {
    if (!uploads().remove(id)) throw ProtocolError("there is no uploaded voice '" + id + "'", "id", "voice_not_found", 404);
    return {{"id", id}, {"object", "audio.voice.deleted"}, {"deleted", true}};
}

SpeakerSampleStore & SpeechService::uploads() const {
    if (!voices_) throw ProtocolError("this server keeps no voices: it was started without --voices-dir", nullptr, "uploads_disabled", 403);
    return *voices_;
}

ServedModel & SpeechService::pick_speech_model(const std::string & name) const {
    ServedModel * m = pick_model(models_, Capability::Speech, name);
    if (!m) throw ProtocolError("no model that speaks text is loaded", "model", "model_not_found", 404);
    return *m;
}

std::vector<UploadedVoice> SpeechService::uploaded_voices() const {
    return voices_ ? voices_->list() : std::vector<UploadedVoice>();
}

} // namespace vwedjat::serve
