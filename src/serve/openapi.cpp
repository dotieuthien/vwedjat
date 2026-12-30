// OpenAPI 3 description of the HTTP API, and the Swagger UI page that reads it
// (FastAPI's /openapi.json and /docs in sglang-omni).

#include "serve/openapi.hpp"

namespace vwedjat::serve {

using nlohmann::json;

namespace {

json error_responses() {
    const json body = {{"application/json", {{"schema", {{"$ref", "#/components/schemas/Error"}}}}}};
    const json retry = {{"Retry-After", {{"description", "Seconds to wait before trying again"},
                                          {"schema", {{"type", "integer"}}}}}};
    return {
        {"400", {{"description", "invalid_request: a missing or invalid field; invalid_audio: not a WAV file, or a "
                                 "format or sample rate the model does not take; audio_too_long"}, {"content", body}}},
        {"404", {{"description", "model_not_found: no loaded model serves this endpoint"}, {"content", body}}},
        {"500", {{"description", "internal_error: the model failed; the server log has the details"}, {"content", body}}},
        {"501", {{"description", "not_implemented: the model's code is not written yet"}, {"content", body}}},
        {"503", {{"description", "server_busy: the model's running and queued requests are full; "
                                 "request_aborted: the server is stopping"},
                 {"headers", retry}, {"content", body}}},
    };
}

json model_ids(const std::vector<ServedModel> & models, Capability capability) {
    json ids = json::array();
    for (const auto & m : models) {
        if (m.model->capabilities().supports(capability)) ids.push_back(m.name);
    }
    return ids;
}

json get(const char * summary, const char * description, json response) {
    return {{"get", {{"summary", summary}, {"description", description}, {"responses", {{"200", response}}}}}};
}

} // namespace

json openapi_spec(const std::vector<ServedModel> & models, bool with_metrics) {
    const json asr_models = model_ids(models, Capability::Transcription);
    const json tts_models = model_ids(models, Capability::Speech);

    json transcription = {
        {"summary", "Transcribe audio"},
        {"description", "OpenAI-compatible. The audio must be a WAV file at the model's sample rate (16 kHz for "
                        "Nemotron); stereo is mixed down. With stream=true the response is server-sent events: "
                        "transcript.text.delta, then transcript.text.done."},
        {"requestBody", {{"required", true}, {"content", {{"multipart/form-data", {{"schema", {
            {"type", "object"},
            {"required", {"file"}},
            {"properties", {
                {"file", {{"type", "string"}, {"format", "binary"}, {"description", "WAV, 16-bit PCM or 32-bit float"}}},
                {"model", {{"type", "string"}, {"description", "A served ASR model (its served name or architecture); other names go to the first one"},
                           {"example", asr_models.empty() ? json("whisper-1") : asr_models[0]}}},
                {"language", {{"type", "string"}, {"example", "auto"}, {"description", "Not used yet: the model detects the language"}}},
                {"response_format", {{"type", "string"}, {"enum", {"json", "text"}}, {"default", "json"}}},
                {"stream", {{"type", "boolean"}, {"default", false}}},
            }},
        }}}}}}}},
        {"responses", {
            {"200", {{"description", "The transcript"}, {"content", {
                {"application/json", {{"schema", {{"type", "object"}, {"properties", {{"text", {{"type", "string"}}}}}}}}},
                {"text/plain", {{"schema", {{"type", "string"}}}}},
                {"text/event-stream", {{"schema", {{"type", "string"}}}}},
            }}}},
        }},
    };
    transcription["responses"].update(error_responses());

    json speech = {
        {"summary", "Synthesize speech"},
        {"description", "OpenAI-compatible. With stream=true the body is raw 16-bit mono PCM, sent as it is "
                        "generated; X-Sample-Rate gives the rate."},
        {"requestBody", {{"required", true}, {"content", {{"application/json", {{"schema", {
            {"type", "object"},
            {"required", {"input"}},
            {"properties", {
                {"input", {{"type", "string"}, {"example", "Xin chào"}}},
                {"model", {{"type", "string"}, {"example", tts_models.empty() ? json("tts-1") : tts_models[0]}}},
                {"voice", {{"type", "string"}, {"example", "default"}}},
                {"response_format", {{"type", "string"}, {"enum", {"wav", "pcm"}}, {"default", "wav"}}},
                {"stream", {{"type", "boolean"}, {"default", false}}},
            }},
        }}}}}}}},
        {"responses", {
            {"200", {{"description", "The audio"}, {"content", {
                {"audio/wav", {{"schema", {{"type", "string"}, {"format", "binary"}}}}},
                {"audio/pcm", {{"schema", {{"type", "string"}, {"format", "binary"}}}}},
            }}}},
        }},
    };
    speech["responses"].update(error_responses());

    // OpenAPI has no WebSocket: the upgrade request, with the protocol in the description
    const json realtime_models = [&] {
        json ids = model_ids(models, Capability::RealtimeTranscription);
        for (const auto & id : model_ids(models, Capability::RealtimeConversation)) ids.push_back(id);
        return ids;
    }();
    const json realtime = {
        {"summary", "Live transcription and conversation (WebSocket)"},
        {"description",
         "OpenAI Realtime events over a WebSocket: `ws://HOST/v1/realtime?model=MODEL`. An ASR model transcribes "
         "the user's speech as it comes; a speech-to-speech model (Moshi) talks back, full duplex.\n\n"
         "**Client to server** (both kinds)\n"
         "- `{\"type\": \"input_audio_buffer.append\", \"audio\": \"<base64>\"}`, or a binary frame: mono 16-bit "
         "little-endian PCM at the model's sample rate (16 kHz for Nemotron, 24 kHz for Moshi; given in the "
         "session's created event), e.g. every 100 ms\n"
         "- `{\"type\": \"input_audio_buffer.commit\"}`: ASR, the speaker is done; S2S, the conversation ends\n\n"
         "**Server to client, ASR**\n"
         "- `transcription_session.created`: `session.model`, `session.input_sample_rate`\n"
         "- `conversation.item.input_audio_transcription.delta`: `delta`, the new text\n"
         "- `conversation.item.input_audio_transcription.completed`: `transcript`, the whole text; the server then closes\n\n"
         "One utterance per connection.\n\n"
         "**Server to client, S2S**\n"
         "- `session.created`: `session.model`, `session.input_sample_rate`, `session.output_sample_rate`, "
         "`session.input_frame_samples` (the model's step: 1920 samples, 80 ms, for Moshi)\n"
         "- `response.created`: the conversation is one response that lasts as long as the connection\n"
         "- `response.output_audio.delta`: `delta`, base64 PCM16 of the assistant, one frame per step\n"
         "- `response.output_audio_transcript.delta`: `delta`, the assistant's new text\n"
         "- after the commit: `response.output_audio_transcript.done` (`transcript`), `response.done`; the server then closes\n\n"
         "Send audio without pause, silence included: the assistant answers one frame for each frame it hears. "
         "Live conversations are limited to the model's slots (2 for Moshi); one more gets the busy error at once. "
         "A connection closed without a commit stops the conversation.\n\n"
         "**With `progress=true`:** `vwedjat.input_audio.processed`: `audio_end_ms`, how much of the session's audio, "
         "from its start, is through the model.\n\n"
         "**Both:** `error`: `error.message`. Swagger UI cannot open a WebSocket: try it from the web UI at `/`."},
        {"parameters", {{
            {"name", "model"}, {"in", "query"}, {"required", false},
            {"description", "A served ASR or S2S model (its served name or architecture); default: the first ASR model, "
                            "else the first S2S model"},
            {"schema", {{"type", "string"}, {"example", realtime_models.empty() ? json("whisper-1") : realtime_models[0]}}},
        }, {
            {"name", "progress"}, {"in", "query"}, {"required", false},
            {"description", "Also send vwedjat.input_audio.processed events"},
            {"schema", {{"type", "boolean"}, {"default", false}}},
        }}},
        {"responses", {{"101", {{"description", "Switching to the WebSocket protocol"}}}}},
    };

    json paths = {
        {"/v1/audio/transcriptions", {{"post", transcription}}},
        {"/v1/realtime", {{"get", realtime}}},
        {"/v1/audio/speech", {{"post", speech}}},
        {"/v1/models", get("List models", "The served models: id is the served name (--served-model-name), arch the architecture.",
                           {{"description", "Models"}, {"content", {{"application/json", {{"schema", {{"type", "object"}}}}}}}})},
        {"/model_info", get("Model details", "Task, sample rate and pipeline stages of each served model.",
                            {{"description", "Models"}, {"content", {{"application/json", {{"schema", {{"type", "object"}}}}}}}})},
        {"/health", get("Health", "200 while the server runs.",
                        {{"description", "OK"}, {"content", {{"application/json", {{"schema", {{"type", "object"}}}}}}}})},
    };
    if (with_metrics) {
        paths["/metrics"] = get("Prometheus metrics", "Every vwedjat_* series, in the Prometheus text format.",
                                {{"description", "Metrics"}, {"content", {{"text/plain", {{"schema", {{"type", "string"}}}}}}}});
    }

    return {
        {"openapi", "3.0.3"},
        {"info", {{"title", "vwedjat"}, {"version", "0.1.0"},
                  {"description", "OpenAI-compatible speech API: transcription, speech synthesis and live conversation."},
                  {"license", {{"name", "MIT"}}}}},
        {"paths", paths},
        {"components", {{"schemas", {{"Error", {
            {"type", "object"},
            {"properties", {{"error", {{"type", "object"}, {"properties", {
                {"message", {{"type", "string"}}},
                {"type", {{"type", "string"}, {"enum", {"invalid_request_error", "server_error"}}}},
                {"param", {{"type", "string"}, {"nullable", true}, {"description", "The field at fault"}}},
                {"code", {{"type", "string"}, {"description", "What went wrong, for a program: invalid_request, "
                          "invalid_audio, audio_too_long, model_not_found, not_found, not_implemented, "
                          "internal_error, server_busy, request_aborted"}}}}}}}}},
        }}}}}},
    };
}

const char * swagger_page() {
    // Swagger UI from a pinned CDN release, checked against its hash (SRI)
    return R"(<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>vwedjat API</title>
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5.17.14/swagger-ui.css"
        integrity="sha384-wxLW6kwyHktdDGr6Pv1zgm/VGJh99lfUbzSn6HNHBENZlCN7W602k9VkGdxuFvPn" crossorigin="anonymous">
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://unpkg.com/swagger-ui-dist@5.17.14/swagger-ui-bundle.js"
          integrity="sha384-wmyclcVGX/WhUkdkATwhaK1X1JtiNrr2EoYJ+diV3vj4v6OC5yCeSu+yW13SYJep" crossorigin="anonymous"></script>
  <script>SwaggerUIBundle({ url: "/openapi.json", dom_id: "#swagger-ui", deepLinking: true, tryItOutEnabled: true });</script>
</body>
</html>
)";
}

} // namespace vwedjat::serve
