// OpenAPI 3 description of the HTTP API, and the Swagger UI page that reads it
// (FastAPI's /openapi.json and /docs in sglang-omni).

#include "serve/api/openapi.hpp"

#include "serve/api/protocol.hpp"
#include "serve/audio/audio_encoder.hpp"

#include <map>
#include <string>
#include <vector>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

json error_responses() {
    const json body = {{"application/json", {{"schema", {{"$ref", "#/components/schemas/Error"}}}}}};
    const json retry = {{"Retry-After", {{"description", "Seconds to wait before trying again"},
                                          {"schema", {{"type", "integer"}}}}}};
    return {
        {"400", {{"description", "invalid_request: a missing or invalid field, or a value the model does not take; invalid_audio: not a WAV file, or a "
                                 "format or sample rate the model does not take; audio_too_long; "
                                 "voice_not_found; unsupported_parameter: a field the server or the "
                                 "model does not have"}, {"content", body}}},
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

// The parameters that only some models have (SpeechSupport::model_parameters), as properties of the request.
json model_parameters(const std::vector<ServedModel> & models) {
    std::map<std::string, std::map<std::string, std::string>> fields; // name -> type -> the models that have it
    for (const auto & m : models) {
        if (!m.model->capabilities().supports(Capability::Speech)) continue;
        for (const ModelParameter & p : m.model->speech_support().model_parameters) {
            std::string & of = fields[p.name][to_string(p.type)];
            of += (of.empty() ? "" : ", ") + m.name;
        }
    }
    json properties = json::object();
    for (const auto & [name, types] : fields) {
        json any = json::array();
        for (const auto & [type, of] : types) any.push_back({{"type", type}, {"description", "Only for " + of}});
        properties[name] = any.size() == 1 ? any[0] : json::object({{"anyOf", any}});
    }
    return properties;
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
                {"language", {{"type", "string"}, {"example", "en"}, {"description", "Language of the audio, such as en or ja. Without it, or for a model that does not take one, the model detects it"}}},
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
        {"description", "OpenAI-compatible. The audio is mono, at the model's rate unless sample_rate asks for "
                        "another; X-Sample-Rate gives it. With stream=true it is sent as it is generated (a streamed WAV has 0xFFFFFFFF as its "
                        "sizes). With stream_format=sse it comes in server-sent events: speech.audio.delta, whose audio "
                        "is the next bytes of the file in base64, then speech.audio.done, or error. A field the server or "
                        "the model does not support is refused, not ignored: /model_info lists what each model takes."},
        {"requestBody", {{"required", true}, {"content", {{"application/json", {{"schema", {
            {"type", "object"},
            {"required", {"input"}},
            {"properties", {
                {"input", {{"type", "string"}, {"minLength", 1}, {"example", "Xin chào"}}},
                {"model", {{"type", "string"}, {"example", tts_models.empty() ? json("tts-1") : tts_models[0]}}},
                {"voice", {{"type", "string"}, {"default", "default"}, {"description", "A name from /v1/audio/voices, also as {\"id\": name}"}}},
                {"response_format", {{"type", "string"}, {"enum", audio_formats()}, {"default", "wav"}}},
                {"stream", {{"type", "boolean"}, {"default", false}}},
                {"stream_format", {{"type", "string"}, {"enum", {"audio", "sse"}}, {"default", "audio"}, {"description", "sse implies stream"}}},
                {"seed", {{"type", "integer"}, {"description", "Per model, as the fields below: which it takes, and their range"}}},
                {"temperature", {{"type", "number"}}},
                {"top_p", {{"type", "number"}}},
                {"top_k", {{"type", "integer"}}},
                {"repetition_penalty", {{"type", "number"}}},
                {"max_new_tokens", {{"type", "integer"}}},
                {"speed", {{"type", "number"}, {"description", "1 is the normal pace"}}},
                {"instructions", {{"type", "string"}, {"description", "The style of the delivery"}}},
                {"language", {{"type", "string"}, {"description", "BCP 47 (vi, en-US), of those /model_info lists"}}},
                {"sample_rate", {{"type", "integer"}, {"description", "8000, 16000, 24000, 48000 or the model's"}}},
                {"ref_audio", {{"type", "string"}, {"description", "A recording of the speaker to sound like, for a model with voice_cloning: a WAV of 1 to 30 s as a data URL (data:audio/wav;base64,...)"}}},
                {"ref_text", {{"type", "string"}, {"description", "What ref_audio says"}}},
            }},
        }}}}}}}},
        {"responses", {
            {"200", {{"description", "The audio"}, {"content", {
                {"audio/wav", {{"schema", {{"type", "string"}, {"format", "binary"}}}}},
                {"audio/pcm", {{"schema", {{"type", "string"}, {"format", "binary"}}}}},
                {"audio/mpeg", {{"schema", {{"type", "string"}, {"format", "binary"}}}}},
                {"audio/ogg", {{"schema", {{"type", "string"}, {"format", "binary"}}}}},
                {"text/event-stream", {{"schema", {{"type", "string"}}}}},
            }}}},
        }},
    };
    speech["responses"].update(error_responses());
    speech["requestBody"]["content"]["application/json"]["schema"]["properties"].update(model_parameters(models));

    json voices = get("List voices", "The voices of a TTS model; the uploaded ones too, with their details in "
                      "uploaded_voices. default_voice is the one a request without a voice gets; null: the model needs one.",
                      {{"description", "Voices"}, {"content", {{"application/json", {{"schema", {{"type", "object"}}}}}}}});
    voices["get"]["parameters"] = json::array({{
        {"name", "model"}, {"in", "query"}, {"required", false},
        {"description", "A served TTS model (its served name or architecture); default: the first one"},
        {"schema", {{"type", "string"}}},
    }});
    voices["get"]["responses"]["404"] = error_responses()["404"];

    const json error_body = {{"application/json", {{"schema", {{"$ref", "#/components/schemas/Error"}}}}}};
    voices["post"] = {
        {"summary", "Upload a voice"},
        {"description", "Keeps a recording as a voice of the models that clone voices, for the voice field of "
                        "/v1/audio/speech. A voice uploaded before under the same name is replaced, and the answer has a "
                        "warning. Needs --voices-dir."},
        {"requestBody", {{"required", true}, {"content", {{"multipart/form-data", {{"schema", {
            {"type", "object"},
            {"required", {"name", "audio_sample", "consent"}},
            {"properties", {
                {"name", {{"type", "string"}, {"pattern", "^[A-Za-z0-9_-]{1,64}$"}}},
                {"audio_sample", {{"type", "string"}, {"format", "binary"}, {"description", "WAV, 1 to 30 s, up to 10 MiB"}}},
                {"consent", {{"type", "string"}, {"description", "How the speaker agreed to this use; kept with the voice, not checked"}}},
                {"ref_text", {{"type", "string"}, {"description", "What the recording says"}}},
            }},
        }}}}}}}},
        {"responses", {
            {"200", {{"description", "The voice; its id is its name"}, {"content", {{"application/json", {{"schema", {{"type", "object"}}}}}}}}},
            {"400", {{"description", "invalid_request, invalid_audio, unsupported_parameter"}, {"content", error_body}}},
            {"403", {{"description", "uploads_disabled: no --voices-dir"}, {"content", error_body}}},
            {"404", {{"description", "model_not_found: no loaded model clones voices"}, {"content", error_body}}},
            {"409", {{"description", "voice_exists: a model has a voice of this name; too_many_voices"}, {"content", error_body}}},
        }},
    };
    const json delete_voice = {
        {"summary", "Delete an uploaded voice"},
        {"parameters", json::array({{{"name", "id"}, {"in", "path"}, {"required", true}, {"schema", {{"type", "string"}}}}})},
        {"responses", {
            {"200", {{"description", "Deleted"}, {"content", {{"application/json", {{"schema", {{"type", "object"}}}}}}}}},
            {"403", {{"description", "uploads_disabled: no --voices-dir"}, {"content", error_body}}},
            {"404", {{"description", "voice_not_found: a model's own voices cannot be deleted"}, {"content", error_body}}},
        }},
    };

    // OpenAPI has no WebSocket: the upgrade request, with the protocol in the description
    const json realtime = {
        {"summary", "Live transcription (WebSocket)"},
        {"description",
         "OpenAI Realtime transcription events over a WebSocket: `ws://HOST/v1/realtime?model=MODEL`. "
         "Send audio while the speaker talks; the text comes back as it is decoded.\n\n"
         "**Client to server**\n"
         "- `{\"type\": \"input_audio_buffer.append\", \"audio\": \"<base64>\"}`, or a binary frame: mono 16-bit "
         "little-endian PCM at the model's sample rate (16 kHz for Nemotron, given in `session.created`), e.g. every 100 ms\n"
         "- `{\"type\": \"input_audio_buffer.commit\"}` when the speaker is done\n\n"
         "**Server to client**\n"
         "- `transcription_session.created`: `session.model`, `session.input_sample_rate`\n"
         "- `conversation.item.input_audio_transcription.delta`: `delta`, the new text\n"
         "- `conversation.item.input_audio_transcription.completed`: `transcript`, the whole text; the server then closes\n"
         "- `error`: `error.message`\n\n"
         "One utterance per connection. Swagger UI cannot open a WebSocket: try it from the web UI at `/` (Record)."},
        {"parameters", {{
            {"name", "model"}, {"in", "query"}, {"required", false},
            {"description", "A served ASR model (its served name or architecture); default: the first one"},
            {"schema", {{"type", "string"}, {"example", asr_models.empty() ? json("whisper-1") : asr_models[0]}}},
        }}},
        {"responses", {{"101", {{"description", "Switching to the WebSocket protocol"}}}}},
    };

    json paths = {
        {"/v1/audio/transcriptions", {{"post", transcription}}},
        {"/v1/realtime", {{"get", realtime}}},
        {"/v1/audio/speech", {{"post", speech}}},
        {"/v1/audio/voices", voices},
        {"/v1/audio/voices/{id}", {{"delete", delete_voice}}},
        {"/v1/models", get("List models", "The served models: id is the served name (--served-model-name), arch the architecture.",
                           {{"description", "Models"}, {"content", {{"application/json", {{"schema", {{"type", "object"}}}}}}}})},
        {"/model_info", get("Model details", "Task, sample rate and pipeline stages of each served model, and the voices and "
                            "parameters of one that speaks.",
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
                  {"description", "OpenAI-compatible speech API: transcription and speech synthesis."},
                  {"license", {{"name", "MIT"}}}}},
        {"paths", paths},
        {"components", {{"schemas", {{"Error", {
            {"type", "object"},
            {"properties", {{"error", {{"type", "object"}, {"properties", {
                {"message", {{"type", "string"}}},
                {"type", {{"type", "string"}, {"enum", {"invalid_request_error", "server_error"}}}},
                {"param", {{"type", "string"}, {"nullable", true}, {"description", "The field at fault"}}},
                {"code", {{"type", "string"}, {"description", "What went wrong, for a program: invalid_request, "
                          "invalid_audio, audio_too_long, voice_not_found, unsupported_parameter, "
                          "model_not_found, not_found, uploads_disabled, voice_exists, too_many_voices, not_implemented, "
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
