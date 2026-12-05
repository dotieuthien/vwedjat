#include "serve/protocol.hpp"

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
            if (!j[key].is_string()) throw ProtocolError(std::string("'") + key + "' must be a string");
            out = j[key].get<std::string>();
        }
    };
    str("model", req.model);
    str("input", req.input);
    str("voice", req.voice);
    str("response_format", req.response_format);
    if (j.contains("stream") && !j["stream"].is_null()) {
        if (!j["stream"].is_boolean()) throw ProtocolError("'stream' must be a boolean");
        req.stream = j["stream"].get<bool>();
    }

    if (req.input.empty()) {
        throw ProtocolError("'input' is required");
    }
    if (req.response_format != "wav" && req.response_format != "pcm") {
        throw ProtocolError("response_format must be wav or pcm"); // TODO: mp3, opus, flac
    }
    return req;
}

void SpeechToTextForm::validate() const {
    if (file.empty()) {
        throw ProtocolError("'file' is required (multipart/form-data)");
    }
    if (response_format != "json" && response_format != "text") {
        throw ProtocolError("response_format must be json or text"); // TODO: verbose_json, srt, vtt
    }
}

json model_card(const Model & model) {
    return {{"id", model.arch()}, {"object", "model"}, {"created", 0}, {"owned_by", "vwedjat"},
            {"task", to_string(model.task())}};
}

json model_info(const Model & model) {
    json stages = json::array();
    for (const StageConfig & s : model.pipeline_config().stages) {
        stages.push_back({{"name", s.name}, {"scheduler", to_string(s.scheduler)},
                          {"next", s.next.empty() ? json(nullptr) : json(s.next)}});
    }
    return {{"id", model.arch()}, {"task", to_string(model.task())}, {"sample_rate", model.sample_rate()},
            {"details", model.describe()}, {"stages", stages}};
}

json error_response(const std::string & message, int status) {
    const char * type = status < 500 ? "invalid_request_error" : "server_error";
    return {{"error", {{"message", message}, {"type", type}, {"code", nullptr}}}};
}

} // namespace vwedjat::serve
