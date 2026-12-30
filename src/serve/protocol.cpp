#include "serve/protocol.hpp"

#include "serve/audio_encoder.hpp"
#include "serve/speaker_sample_store.hpp"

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

const NumberField kNumberFields[] = {
    {"seed",               true,  0.0, double(std::numeric_limits<int64_t>::max()), false, "an integer from 0 to 2^63-1"},
    {"temperature",        false, 0.0, 2.0,                                         false, "a number from 0 to 2"},
    {"top_p",              false, 0.0, 1.0,                                         true,  "a number above 0, up to 1"},
    {"top_k",              true,  1.0, double(std::numeric_limits<int32_t>::max()), false, "an integer from 1"},
    {"repetition_penalty", false, 0.0, 2.0,                                         true,  "a number above 0, up to 2"},
    {"max_new_tokens",     true,  1.0, double(std::numeric_limits<int32_t>::max()), false, "an integer from 1"},
    {"speed",              false, 0.25, 4.0,                                        false, "a number from 0.25 to 4"},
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

constexpr int kSampleRates[] = {8000, 16000, 24000, 48000}; // and the model's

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

void check_length(const char * param, const std::string & text) {
    const size_t n = n_characters(text);
    if (n <= size_t(kMaxSpeechInput)) return;
    throw ProtocolError(std::string("'") + param + "' has " + std::to_string(n) + " characters; the limit is " +
                            std::to_string(kMaxSpeechInput), param, "input_too_long");
}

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
        } else if (key == "sample_rate") {
            if (!value.is_number_integer() || value.get<double>() < 1 || value.get<double>() > 1e6) {
                throw ProtocolError("'sample_rate' must be a rate in Hz", "sample_rate");
            }
            req.sample_rate = value.get<int>();
        } else if (key == "language") {
            req.language = text(key, value);
        } else if (key == "instructions") {
            const std::string instructions = text(key, value);
            check_length("instructions", instructions);
            if (!instructions.empty()) req.params[key] = instructions;
        } else if (key == "ref_audio") {
            req.ref_audio = text(key, value);
        } else if (key == "ref_text") {
            req.ref_text = text(key, value);
            check_length("ref_text", req.ref_text);
        } else {
            const auto * field = std::find_if(std::begin(kNumberFields), std::end(kNumberFields),
                                              [&, &name = key](const NumberField & f) { return name == f.name; });
            if (field != std::end(kNumberFields)) {
                req.params[key] = number_param(*field, value);
                if (key == "speed" && value.get<double>() == 1.0) req.params.erase(key); // asks for nothing
            } else {
                throw ProtocolError("this server does not support the field '" + key + "'", key.c_str(), "unsupported_parameter");
            }
        }
    }

    if (req.input.empty()) {
        throw ProtocolError("'input' is required", "input");
    }
    check_length("input", req.input);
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
    if (stream_format != "audio" && stream_format != "sse") {
        throw ProtocolError("stream_format must be audio or sse", "stream_format");
    }
    req.sse = stream_format == "sse";
    if (req.sse) req.stream = true;
    return req;
}

bool CreateSpeechRequest::resolve(const std::string & name, const SpeechSupport & support, int model_rate,
                                  const std::vector<UploadedVoice> & uploaded) {
    for (const auto & param : params) {
        if (contains(support.parameters, param.first)) continue;
        throw ProtocolError(name + " does not support '" + param.first + "'" +
                                (support.parameters.empty() ? "" : "; it takes " + joined(support.parameters)),
                            param.first.c_str(), "unsupported_parameter");
    }
    if (sample_rate != 0 && sample_rate != model_rate &&
        std::find(std::begin(kSampleRates), std::end(kSampleRates), sample_rate) == std::end(kSampleRates)) {
        std::string rates;
        for (int rate : kSampleRates) rates += std::to_string(rate) + ", ";
        throw ProtocolError("'sample_rate' must be one of " + rates + "or the model's " + std::to_string(model_rate), "sample_rate");
    }
    if (!language.empty()) {
        if (support.languages.empty()) {
            throw ProtocolError(name + " does not support 'language'", "language", "unsupported_parameter");
        }
        const std::string * found = find_language(support.languages, language);
        if (!found) {
            throw ProtocolError(name + " does not speak '" + language + "'; it speaks " + joined(support.languages), "language");
        }
        params["language"] = *found;
    }
    if (!ref_audio.empty()) {
        if (!support.voice_cloning) {
            throw ProtocolError(name + " does not support 'ref_audio': it cannot clone a voice", "ref_audio", "unsupported_parameter");
        }
        return false;
    }
    const std::string wanted = ascii_lower(voice);
    for (const std::string & v : support.voices) {
        if (ascii_lower(v) != wanted) continue;
        params["voice"] = v;
        return false;
    }
    if (voice.empty() || wanted == "default") return false;
    std::vector<std::string> has = support.voices;
    if (support.voice_cloning) {
        for (const UploadedVoice & v : uploaded) {
            if (ascii_lower(v.name) == wanted) return true;
            has.push_back(v.name);
        }
    }
    throw ProtocolError(name + " has no voice '" + voice + "'; it has " + (has.empty() ? "only its default" : joined(has)),
                        "voice", "voice_not_found");
}

void SpeechToTextForm::validate() const {
    if (file.empty()) {
        throw ProtocolError("'file' is required (multipart/form-data)", "file");
    }
    if (response_format != "json" && response_format != "text") {
        throw ProtocolError("response_format must be json or text", "response_format"); // TODO: verbose_json, srt, vtt
    }
}

void CreateSpeechRequest::check_speaker(const std::string & name, const SpeechSupport & support, const SpeakerReference * speaker) const {
    if (!speaker) {
        if (support.speech_reference_required) {
            throw ProtocolError(name + " has no voice of its own: give a recording in 'ref_audio', or the name of an uploaded 'voice'",
                                "ref_audio");
        }
        return;
    }
    if (support.speech_reference_text_required && speaker->text.empty()) {
        throw ProtocolError(name + " needs to know what the recording says: give 'ref_text' with 'ref_audio', or upload the voice with it",
                            "ref_text");
    }
    if (support.speech_reference_text_excludes_instructions && !speaker->text.empty() && params.count("instructions")) {
        throw ProtocolError(name + " takes 'instructions' or the text of a recording, not both", "instructions");
    }
}

std::string ascii_lower(std::string text) {
    for (char & c : text) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return text;
}

bool is_text(const std::string & text) {
    try {
        json(text).dump(); // it refuses what is not UTF-8
    } catch (const json::exception &) {
        return false;
    }
    return n_characters(text) <= size_t(kMaxSpeechInput);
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
    return {{"model", name}, {"default_voice", support.speech_reference_required ? json(nullptr) : json(default_voice(support))},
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
    if (model.capabilities().speech) {
        const SpeechSupport support = model.speech_support();
        info["speech"] = {{"voices", support.voices}, {"default_voice", support.speech_reference_required ? json(nullptr) : json(default_voice(support))},
                          {"parameters", support.parameters}, {"languages", support.languages},
                          {"voice_cloning", support.voice_cloning},
                          {"speech_reference_required", support.speech_reference_required},
                          {"speech_reference_text_required", support.speech_reference_text_required},
                          {"speech_reference_text_excludes_instructions", support.speech_reference_text_excludes_instructions}};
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
