#include "serve/api/protocol.hpp"

#include "serve/audio/audio_encoder.hpp"
#include "serve/speech/speaker_sample_store.hpp"

#include <vwedjat/schedulers.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <utility>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

// the fields that are parameters of the model; "voice" and "language" are found by the SpeechService
const SpeechParameter kParameterFields[] = {
    SpeechParameter::Seed,              SpeechParameter::Temperature,  SpeechParameter::TopP,  SpeechParameter::TopK,
    SpeechParameter::RepetitionPenalty, SpeechParameter::MaxNewTokens, SpeechParameter::Speed, SpeechParameter::Instructions,
};

bool contains(const std::vector<std::string> & list, const std::string & value) {
    return std::find(list.begin(), list.end(), value) != list.end();
}

bool is_blank(const std::string & text) {
    return text.find_first_not_of(" \t\r\n\f\v") == std::string::npos;
}

// null: the model has none, and every request names a recording
json default_voice(const SpeechSupport & support) {
    if (support.voice_cloning && support.voice_cloning->speech_reference_required) return nullptr;
    return support.voices.empty() ? "default" : support.voices.front();
}

std::string text(const json & value, const char * field) {
    return std::get<std::string>(to_param(field, ParamType::Text, value));
}

// What each field of the request does, but those of kParameterFields.
using ReadField = void (*)(CreateSpeechRequest & req, const json & value);
const std::map<std::string, ReadField> kFields = {
    {"model",           [](CreateSpeechRequest & req, const json & value) { req.model = text(value, "model"); }},
    {"input",           [](CreateSpeechRequest & req, const json & value) { req.input = text(value, "input"); }},
    {"response_format", [](CreateSpeechRequest & req, const json & value) { req.response_format = text(value, "response_format"); }},
    {"language",        [](CreateSpeechRequest & req, const json & value) { req.language = text(value, "language"); }},
    {"ref_audio",       [](CreateSpeechRequest & req, const json & value) { req.ref_audio = text(value, "ref_audio"); }},
    {"ref_text",        [](CreateSpeechRequest & req, const json & value) { req.ref_text = text(value, "ref_text"); }},
    {"stream",          [](CreateSpeechRequest & req, const json & value) { req.stream = std::get<bool>(to_param("stream", ParamType::Boolean, value)); }},
    {"stream_format",   [](CreateSpeechRequest & req, const json & value) {
        const std::string format = text(value, "stream_format");
        if (format != "audio" && format != "sse") {
            throw ProtocolError("stream_format must be audio or sse", "stream_format");
        }
        req.sse = format == "sse";
    }},
    {"voice",           [](CreateSpeechRequest & req, const json & value) {
        const bool object = value.is_object() && value.size() == 1 && value.contains("id") && value["id"].is_string();
        if (!object && !value.is_string()) throw ProtocolError("'voice' must be a string or {\"id\": string}", "voice");
        req.voice = (object ? value["id"] : value).get<std::string>();
    }},
    {"sample_rate",     [](CreateSpeechRequest & req, const json & value) {
        if (!value.is_number_integer() || value.get<double>() < 1 || value.get<double>() > 1e6) {
            throw ProtocolError("'sample_rate' must be a rate in Hz", "sample_rate");
        }
        req.sample_rate = value.get<int>();
    }},
};

const SpeechParameter * find_parameter_field(const std::string & name) {
    const auto * found = std::find_if(std::begin(kParameterFields), std::end(kParameterFields),
                                      [&](SpeechParameter p) { return name == to_string(p); });
    return found == std::end(kParameterFields) ? nullptr : found;
}

} // namespace

ParamValue to_param(const std::string & name, ParamType type, const json & value) {
    switch (type) {
        case ParamType::Boolean:
            if (value.is_boolean()) return value.get<bool>();
            break;
        case ParamType::Integer:
            if (value.is_number_integer() &&
                !(value.is_number_unsigned() && value.get<uint64_t>() > uint64_t(std::numeric_limits<int64_t>::max()))) return value.get<int64_t>();
            throw ProtocolError("'" + name + "' must be an integer of 64 bits", name.c_str());
        case ParamType::Number:
            if (value.is_number()) return value.get<double>();
            break;
        case ParamType::Text:
            if (value.is_string()) return value.get<std::string>();
            break;
    }
    throw ProtocolError("'" + name + "' must be a " + to_string(type), name.c_str());
}

bool is_speech_field(const std::string & name) {
    return kFields.count(name) > 0 || find_parameter_field(name);
}

CreateSpeechRequest CreateSpeechRequest::from_json(const std::string & body) {
    json j;
    try {
        j = json::parse(body);
    } catch (const std::exception &) {
        throw ProtocolError("body must be JSON");
    }
    if (!j.is_object()) {
        throw ProtocolError("body must be a JSON object");
    }

    CreateSpeechRequest req;
    for (const auto & [key, value] : j.items()) {
        if (value.is_null()) continue; // as if absent
        const auto field = kFields.find(key);
        if (field != kFields.end()) {
            field->second(req, value);
        } else if (const SpeechParameter * parameter = find_parameter_field(key)) {
            ParamValue param = to_param(key, type_of(*parameter), value);
            if (param != ParamValue(std::string())) req.params[key] = std::move(param); // empty instructions are none
        } else {
            req.model_params[key] = value;
        }
    }

    if (is_blank(req.input)) {
        throw ProtocolError("'input' is required, and not only spaces", "input");
    }
    if (!contains(audio_formats(), req.response_format)) {
        const bool other_build = req.response_format == "mp3" || req.response_format == "opus";
        throw ProtocolError((other_build ? "this server was built without " + req.response_format + "; " : std::string()) +
                                "response_format must be one of " + joined(audio_formats()), "response_format");
    }
    if (!req.ref_text.empty() && req.ref_audio.empty()) {
        throw ProtocolError("'ref_text' is what 'ref_audio' says, which is not given", "ref_text");
    }
    if (!req.ref_audio.empty() && !req.voice.empty() && ascii_lower(req.voice) != "default") {
        throw ProtocolError("give 'voice' or 'ref_audio', not both", "voice");
    }
    if (req.sse) req.stream = true;
    return req;
}

void SpeechToTextForm::validate() const {
    if (file.empty()) {
        throw ProtocolError("'file' is required (multipart/form-data)", "file");
    }
    if (response_format != "json" && response_format != "text") {
        throw ProtocolError("response_format must be json or text", "response_format"); // TODO: verbose_json, srt, vtt
    }
}

std::string joined(const std::vector<std::string> & list) {
    std::string out;
    for (const std::string & s : list) out += (out.empty() ? "" : ", ") + s;
    return out;
}

std::string ascii_lower(std::string text) {
    for (char & c : text) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return text;
}

json voice_list(const std::string & name, const SpeechSupport & support, const std::vector<UploadedVoice> & uploaded) {
    json voices = support.voices, details = json::array();
    if (support.voice_cloning) { // they are no use to a model that cannot clone
        for (const UploadedVoice & v : uploaded) {
            voices.push_back(v.name);
            json entry = {{"id", v.name}, {"name", v.name}, {"consent", v.consent}, {"created_at", v.created_at},
                          {"file_size", v.file_size}, {"mime_type", "audio/wav"}};
            if (!v.text.empty()) entry["ref_text"] = v.text;
            details.push_back(std::move(entry));
        }
    }
    return {{"model", name}, {"default_voice", default_voice(support)},
            {"voices", voices}, {"uploaded_voices", details}};
}

json model_card(const std::string & name, const Model & model) {
    return {{"id", name}, {"object", "model"}, {"created", 0}, {"owned_by", "vwedjat"},
            {"arch", model.arch()}, {"task", to_string(model.task())}};
}

json model_info(const std::string & name, const Model & model, const PipelineConfig & config) {
    json stages = json::array();
    for (const StageConfig & s : config.stages) {
        stages.push_back({{"name", s.name}, {"scheduler", stage_scheduler(model, s)->name()},
                          {"next", s.next.empty() ? json(nullptr) : json(s.next)},
                          {"max_slots", s.params.max_slots}, {"max_batch_size", s.params.max_batch_size},
                          {"max_batch_units", s.params.max_batch_units}});
    }
    json info = {{"id", name}, {"arch", model.arch()}, {"task", to_string(model.task())}, {"sample_rate", model.sample_rate()},
                 {"capabilities", to_strings(model.capabilities())}, {"details", model.describe()}, {"stages", stages}};
    if (model.capabilities().supports(Capability::Speech)) {
        const SpeechSupport support = model.speech_support();
        const VoiceCloning  cloning = support.voice_cloning.value_or(VoiceCloning{});
        json parameters = json::array();
        for (const SpeechParameter parameter : support.parameters) parameters.push_back(to_string(parameter));
        json model_parameters = json::array();
        for (const ModelParameter & p : support.model_parameters) model_parameters.push_back({{"name", p.name}, {"type", to_string(p.type)}});
        info["speech"] = {{"voices", support.voices}, {"default_voice", default_voice(support)},
                          {"parameters", parameters}, {"model_parameters", model_parameters}, {"languages", support.languages},
                          {"voice_cloning", support.voice_cloning.has_value()},
                          {"speech_reference_required", cloning.speech_reference_required},
                          {"speech_reference_text_required", cloning.speech_reference_text_required},
                          {"speech_reference_text_excludes_instructions", cloning.speech_reference_text_excludes_instructions}};
    }
    return info;
}

json error_object(const std::string & message, int status, const std::string & code, const std::string & param) {
    return {{"message", message},
            {"type", status < 500 ? "invalid_request_error" : "server_error"},
            {"param", param.empty() ? json(nullptr) : json(param)},
            {"code", code}};
}

json error_object(const ProtocolError & e) {
    return error_object(e.what(), e.status, e.code, e.param);
}

json error_response(const std::string & message, int status, const std::string & code, const std::string & param) {
    return {{"error", error_object(message, status, code, param)}};
}

json error_response(const ProtocolError & e) {
    return {{"error", error_object(e)}};
}

} // namespace vwedjat::serve
