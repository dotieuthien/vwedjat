#include "serve/protocol.hpp"

#include <vwedjat/schedulers.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

// A number a client may set, when the model lists it (SpeechSupport::parameters).
struct NumberField {
    const char * name;
    bool         integer;
    double       min, max;
    bool         above_min; // min itself is refused
    const char * range;     // for the message
};

const NumberField kSamplingFields[] = {
    {"seed",               true,  0.0, double(std::numeric_limits<int64_t>::max()), false, "an integer from 0 to 2^63-1"},
    {"temperature",        false, 0.0, 2.0,                                         false, "a number from 0 to 2"},
    {"top_p",              false, 0.0, 1.0,                                         true,  "a number above 0, up to 1"},
    {"top_k",              true,  1.0, double(std::numeric_limits<int32_t>::max()), false, "an integer from 1"},
    {"repetition_penalty", false, 0.0, 2.0,                                         true,  "a number above 0, up to 2"},
    {"max_new_tokens",     true,  1.0, double(std::numeric_limits<int32_t>::max()), false, "an integer from 1"},
};

// The value as OmniRequest::params holds it. Throws ProtocolError.
std::string number_param(const NumberField & f, const json & value) {
    bool ok = f.integer ? value.is_number_integer() : value.is_number();
    if (ok) {
        const double v = value.get<double>();
        ok = v <= f.max && (f.above_min ? v > f.min : v >= f.min);
    }
    // 2^63 and the integers just below it are the same double
    if (ok && value.is_number_unsigned()) ok = value.get<uint64_t>() <= uint64_t(std::numeric_limits<int64_t>::max());
    if (!ok) throw ProtocolError(std::string("'") + f.name + "' must be " + f.range, f.name);
    return value.dump();
}

// Fields of OpenAI's that this server does not have, with a value that asks for nothing:
// clients send them by default.
bool asks_nothing(const std::string & key, const json & value) {
    if (key == "speed") return value.is_number() && value.get<double>() == 1.0;
    if (key == "instructions") return value.is_string() && value.get_ref<const std::string &>().empty();
    return false;
}

size_t n_characters(const std::string & utf8) {
    return size_t(std::count_if(utf8.begin(), utf8.end(), [](char c) { return (uint8_t(c) & 0xC0) != 0x80; }));
}

bool contains(const std::vector<std::string> & list, const std::string & value) {
    return std::find(list.begin(), list.end(), value) != list.end();
}

std::string joined(const std::vector<std::string> & list) {
    std::string out;
    for (const std::string & s : list) out += (out.empty() ? "" : ", ") + s;
    return out;
}

std::string default_voice(const SpeechSupport & support) {
    return support.voices.empty() ? "default" : support.voices.front();
}

} // namespace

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
    auto text = [](const std::string & key, const json & value) {
        if (!value.is_string()) throw ProtocolError("'" + key + "' must be a string", key.c_str());
        return value.get<std::string>();
    };
    std::string stream_format = "audio";
    for (const auto & [key, value] : j.items()) {
        if (value.is_null()) continue; // as if absent
        if (key == "model") {
            req.model = text(key, value);
        } else if (key == "input") {
            req.input = text(key, value);
        } else if (key == "voice") {
            const bool object = value.is_object() && value.size() == 1 && value.contains("id") && value["id"].is_string();
            if (!object && !value.is_string()) throw ProtocolError("'voice' must be a string or {\"id\": string}", "voice");
            req.voice = (object ? value["id"] : value).get<std::string>();
        } else if (key == "response_format") {
            req.response_format = text(key, value);
        } else if (key == "stream") {
            if (!value.is_boolean()) throw ProtocolError("'stream' must be a boolean", "stream");
            req.stream = value.get<bool>();
        } else if (key == "stream_format") {
            stream_format = text(key, value);
        } else {
            const auto * field = std::find_if(std::begin(kSamplingFields), std::end(kSamplingFields),
                                              [&, &name = key](const NumberField & f) { return name == f.name; });
            if (field != std::end(kSamplingFields)) {
                req.params[key] = number_param(*field, value);
            } else if (!asks_nothing(key, value)) {
                throw ProtocolError("this server does not support the field '" + key + "'", key.c_str(), "unsupported_parameter");
            }
        }
    }

    if (req.input.empty()) {
        throw ProtocolError("'input' is required", "input");
    }
    if (const size_t n = n_characters(req.input); n > size_t(kMaxSpeechInput)) {
        throw ProtocolError("'input' has " + std::to_string(n) + " characters; the limit is " + std::to_string(kMaxSpeechInput),
                            "input", "input_too_long");
    }
    if (req.response_format != "wav" && req.response_format != "pcm") {
        throw ProtocolError("response_format must be wav or pcm", "response_format"); // TODO: mp3, opus, flac
    }
    if (stream_format != "audio" && stream_format != "sse") {
        throw ProtocolError("stream_format must be audio or sse", "stream_format");
    }
    req.sse = stream_format == "sse";
    if (req.sse) req.stream = true;
    return req;
}

void CreateSpeechRequest::resolve(const std::string & name, const SpeechSupport & support) {
    for (const auto & param : params) {
        if (contains(support.parameters, param.first)) continue;
        throw ProtocolError(name + " does not support '" + param.first + "'" +
                                (support.parameters.empty() ? "" : "; it takes " + joined(support.parameters)),
                            param.first.c_str(), "unsupported_parameter");
    }
    if (contains(support.voices, voice)) {
        params["voice"] = voice;
    } else if (!voice.empty() && voice != "default") {
        throw ProtocolError(name + " has no voice '" + voice + "'; it has " +
                                (support.voices.empty() ? "only its default" : joined(support.voices)),
                            "voice", "voice_not_found");
    }
}

void SpeechToTextForm::validate() const {
    if (file.empty()) {
        throw ProtocolError("'file' is required (multipart/form-data)", "file");
    }
    if (response_format != "json" && response_format != "text") {
        throw ProtocolError("response_format must be json or text", "response_format"); // TODO: verbose_json, srt, vtt
    }
}

json voice_list(const std::string & name, const SpeechSupport & support) {
    return {{"model", name}, {"default_voice", default_voice(support)}, {"voices", support.voices},
            {"uploaded_voices", json::array()}}; // TODO: uploads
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
    if (model.capabilities().speech) {
        const SpeechSupport support = model.speech_support();
        info["speech"] = {{"voices", support.voices}, {"default_voice", default_voice(support)},
                          {"parameters", support.parameters}};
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
