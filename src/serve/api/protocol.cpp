#include "serve/api/protocol.hpp"

#include <vwedjat/schedulers.hpp>

namespace vwedjat::serve {

using nlohmann::json;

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
    auto str = [&](const char * key, std::string & out) {
        if (j.contains(key) && !j[key].is_null()) {
            if (!j[key].is_string()) throw ProtocolError(std::string("'") + key + "' must be a string", key);
            out = j[key].get<std::string>();
        }
    };
    str("model", req.model);
    str("input", req.input);
    str("voice", req.voice);
    str("response_format", req.response_format);
    if (j.contains("stream") && !j["stream"].is_null()) {
        if (!j["stream"].is_boolean()) throw ProtocolError("'stream' must be a boolean", "stream");
        req.stream = j["stream"].get<bool>();
    }

    if (req.input.empty()) {
        throw ProtocolError("'input' is required", "input");
    }
    if (req.response_format != "wav" && req.response_format != "pcm") {
        throw ProtocolError("response_format must be wav or pcm", "response_format"); // TODO: mp3, opus, flac
    }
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
    return {{"id", name}, {"arch", model.arch()}, {"task", to_string(model.task())}, {"sample_rate", model.sample_rate()},
            {"capabilities", to_strings(model.capabilities())}, {"details", model.describe()}, {"stages", stages}};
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
