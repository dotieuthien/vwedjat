#include "serve/openai_api.hpp"

#include "serve/audio.hpp"
#include "serve/protocol.hpp"


#include <httplib.h>

#include <exception>
#include <memory>
#include <string>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

void send_json(httplib::Response & res, const json & body, int status = 200) {
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

void send_error(httplib::Response & res, const std::string & message, int status) {
    send_json(res, error_response(message, status), status);
}

// a failed request: 501 while the model code is a TODO, 500 otherwise
void send_failure(httplib::Response & res, const std::string & error) {
    send_error(res, error, error.find("not implemented") != std::string::npos ? 501 : 500);
}

std::string sse(const json & event) {
    return "data: " + event.dump() + "\n\n";
}

// The model named in the request when it serves this task, otherwise the first
// one that does, so clients sending "whisper-1" or "tts-1" still work.
Client * pick(std::vector<ServedModel> & models, Task task, const std::string & name) {
    Client * first = nullptr;
    for (auto & m : models) {
        if (m.model->task() != task) continue;
        if (name == m.model->arch()) return m.client.get();
        if (!first) first = m.client.get();
    }
    return first;
}

// Output of a request read on a streaming response. The first item is read before
// the response starts, so that a failure still gets a proper status code.
struct OpenStream {
    Client *    client;
    std::string request_id;
    StreamItem  first;
    bool        first_pending = true;
    std::string text; // transcription so far

    StreamItem next() {
        if (first_pending) {
            first_pending = false;
            return std::move(first);
        }
        return client->recv(request_id);
    }
};

//
// POST /v1/audio/transcriptions
//

void transcriptions(std::vector<ServedModel> & models, const httplib::Request & req, httplib::Response & res) {
    SpeechToTextForm form;
    auto field = [&](const char * key, const std::string & fallback) {
        return req.form.has_field(key) ? req.form.get_field(key) : fallback;
    };
    if (req.form.has_file("file")) form.file = req.form.get_file("file").content;
    form.model           = field("model", "");
    form.language        = field("language", "");
    form.response_format = field("response_format", "json");
    form.stream          = field("stream", "false") == "true";

    Client * client = nullptr;
    Audio    audio;
    try {
        form.validate();
        client = pick(models, Task::ASR, form.model);
        if (!client) throw ProtocolError("no ASR model is loaded");
        audio = decode_wav(form.file);
        if (audio.sample_rate != int(client->model().sample_rate())) { // TODO: resample
            throw ProtocolError("expected " + std::to_string(client->model().sample_rate()) +
                                " Hz audio, got " + std::to_string(audio.sample_rate));
        }
    } catch (const std::exception & e) {
        return send_error(res, e.what(), 400);
    }

    OmniRequest request;
    request.inputs.pcm = std::move(audio.samples);
    if (!form.language.empty()) request.params["language"] = form.language;
    auto st = std::make_shared<OpenStream>(OpenStream{client, client->submit(request), {}, true, ""});
    st->first = client->recv(st->request_id);
    if (!st->first.error.empty()) {
        return send_failure(res, st->first.error);
    }

    if (!form.stream) {
        std::string text;
        for (;;) {
            StreamItem item = st->next();
            if (!item.error.empty()) return send_failure(res, item.error);
            text += item.data.text;
            if (item.done) break;
        }
        if (form.response_format == "text") {
            res.set_content(text, "text/plain; charset=utf-8");
        } else {
            send_json(res, {{"text", text}});
        }
        return;
    }

    res.set_chunked_content_provider("text/event-stream",
        [st](size_t, httplib::DataSink & sink) {
            const StreamItem item = st->next();
            std::string out;
            if (!item.data.text.empty()) {
                st->text += item.data.text;
                out += sse({{"type", "transcript.text.delta"}, {"delta", item.data.text}});
            }
            if (item.done) {
                out += item.error.empty() ? sse({{"type", "transcript.text.done"}, {"text", st->text}})
                                          : sse({{"type", "error"}, {"error", {{"message", item.error}}}});
            }
            if (!out.empty() && !sink.write(out.data(), out.size())) return false;
            if (item.done) sink.done();
            return true;
        },
        [st](bool success) {
            if (!success) st->client->abort(st->request_id); // client went away
        });
}

//
// POST /v1/audio/speech
//

void speech(std::vector<ServedModel> & models, const httplib::Request & req, httplib::Response & res) {
    CreateSpeechRequest body;
    Client * client = nullptr;
    try {
        body   = CreateSpeechRequest::from_json(req.body);
        client = pick(models, Task::TTS, body.model);
        if (!client) throw ProtocolError("no TTS model is loaded");
    } catch (const std::exception & e) {
        return send_error(res, e.what(), 400);
    }

    OmniRequest request;
    request.inputs.text = body.input;
    if (!body.voice.empty()) request.params["voice"] = body.voice;
    auto st = std::make_shared<OpenStream>(OpenStream{client, client->submit(request), {}, true, ""});
    st->first = client->recv(st->request_id);
    if (!st->first.error.empty()) {
        return send_failure(res, st->first.error);
    }
    const int sample_rate = int(client->model().sample_rate());

    if (!body.stream) {
        std::vector<float> pcm;
        for (;;) {
            StreamItem item = st->next();
            if (!item.error.empty()) return send_failure(res, item.error);
            pcm.insert(pcm.end(), item.data.pcm.begin(), item.data.pcm.end());
            if (item.done) break;
        }
        if (body.response_format == "pcm") {
            res.set_header("X-Sample-Rate", std::to_string(sample_rate));
            res.set_content(encode_pcm16(pcm), "audio/pcm");
        } else {
            res.set_content(encode_wav(pcm, sample_rate), "audio/wav");
        }
        return;
    }

    // stream: raw 16-bit little-endian mono PCM, chunk by chunk
    res.set_header("X-Sample-Rate", std::to_string(sample_rate));
    res.set_chunked_content_provider("audio/pcm",
        [st](size_t, httplib::DataSink & sink) {
            const StreamItem item = st->next();
            if (!item.error.empty()) return false; // headers are sent; cut the stream
            const std::string bytes = encode_pcm16(item.data.pcm);
            if (!bytes.empty() && !sink.write(bytes.data(), bytes.size())) return false;
            if (item.done) sink.done();
            return true;
        },
        [st](bool success) {
            if (!success) st->client->abort(st->request_id);
        });
}

} // namespace

void create_app(httplib::Server & app, std::vector<ServedModel> & models) {
    app.set_exception_handler([](const httplib::Request &, httplib::Response & res, std::exception_ptr ep) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception & e) {
            send_error(res, e.what(), 500);
        } catch (...) {
            send_error(res, "unknown error", 500);
        }
    });

    app.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        send_json(res, {{"status", "ok"}});
    });
    app.Get("/v1/models", [&models](const httplib::Request &, httplib::Response & res) {
        json data = json::array();
        for (const auto & m : models) data.push_back(model_card(*m.model));
        send_json(res, {{"object", "list"}, {"data", data}});
    });
    app.Get("/model_info", [&models](const httplib::Request &, httplib::Response & res) {
        json data = json::array();
        for (const auto & m : models) data.push_back(model_info(*m.model));
        send_json(res, {{"models", data}});
    });
    app.Post("/v1/audio/transcriptions", [&models](const httplib::Request & req, httplib::Response & res) {
        transcriptions(models, req, res);
    });
    app.Post("/v1/audio/speech", [&models](const httplib::Request & req, httplib::Response & res) {
        speech(models, req, res);
    });
    // TODO: /v1/realtime and /v1/audio/speech/stream (WebSocket), /v1/audio/voices
}

} // namespace vwedjat::serve
