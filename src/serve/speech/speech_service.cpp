#include "serve/speech/speech_service.hpp"

#include <algorithm>
#include <iterator>
#include <set>
#include <stdexcept>
#include <utility>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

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
}

SpeechService::GenerateRequest SpeechService::build_generate_request(const CreateSpeechRequest & body) const {
    ServedModel & m = pick_speech_model(body.model);
    const SpeechSupport support = m.model->speech_support();

    OmniRequest request;
    request.inputs.text = body.input;
    request.params      = supported_params(m.name, support, body);
    check_sample_rate(body.sample_rate, int(m.model->sample_rate()));

    if (const std::string * voice = find_voice(support.voices, body.voice)) {
        request.params[to_string(SpeechParameter::Voice)] = *voice;
    } else if (!body.voice.empty() && ascii_lower(body.voice) != "default") {
        throw ProtocolError(m.name + " has no voice '" + body.voice + "'; " +
                                (support.voices.empty() ? "it has no named voices" : "it has " + joined(support.voices)),
                            "voice", "voice_not_found");
    }
    return {&m, std::move(request)};
}

json SpeechService::list_voices(const std::string & model) const {
    const ServedModel & m = pick_speech_model(model);
    return voice_list(m.name, m.model->speech_support());
}

ServedModel & SpeechService::pick_speech_model(const std::string & name) const {
    ServedModel * m = pick_model(models_, Capability::Speech, name);
    if (!m) throw ProtocolError("no model that speaks text is loaded", "model", "model_not_found", 404);
    return *m;
}

} // namespace vwedjat::serve
