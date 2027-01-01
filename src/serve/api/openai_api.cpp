#include "serve/api/openai_api.hpp"

#include "serve/api/openapi.hpp"
#include "serve/api/protocol.hpp"
#include "serve/audio/audio.hpp"
#include "serve/audio/audio_encoder.hpp"
#include "serve/audio/resampler.hpp"
#include "serve/speech/speech_service.hpp"
#include "serve/webui/webui.hpp"

#include <vwedjat/metrics.hpp>

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <deque>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

void send_json(httplib::Response & res, const json & body, int status = 200) {
    res.status = status;
    // a message can quote what a client sent, UTF-8 or not
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void send_error(httplib::Response & res, const ProtocolError & e) {
    if (e.status == 503) res.set_header("Retry-After", "1");
    send_json(res, error_response(e), e.status);
}

// What the client is told of a request the model refused: the message is written for it.
ProtocolError refusal(const std::string & message, const std::string & param) {
    return ProtocolError(message, param.c_str());
}

// What the client is told of a request that failed in the engine. The model's own
// message stays in the server log: it can hold paths and library internals.
ProtocolError failure(const std::string & request_id, const StreamItem & item) {
    const std::string & error = item.error;
    switch (item.error_kind) {
        case ErrorKind::BadRequest:
            return refusal(error, item.error_param);
        case ErrorKind::NotImplemented:
            return ProtocolError(error, nullptr, "not_implemented", 501);
        case ErrorKind::Aborted:
            return ProtocolError("the request was stopped: " + error, nullptr, "request_aborted", 503);
        default:
            std::fprintf(stderr, "vwedjat: request %s failed: %s\n", request_id.c_str(), error.c_str());
            return ProtocolError("the model failed on this request (request " + request_id + "; the server log has the details)",
                                 nullptr, "internal_error", 500);
    }
}

// Throws what the client is told when the model refuses the request. For before admit(): the
// Client checks too, but only once the request has its place, and one that can never succeed
// should not wait for it, keep others from waiting, or be told to retry (503).
void check_request(const ServedModel & m, const OmniRequest & request, const std::string & where = "") {
    try {
        m.model->check_request(request);
    } catch (const BadRequest & e) {
        throw refusal(where + e.what(), e.param);
    }
}

void send_failure(httplib::Response & res, const std::string & request_id, const StreamItem & item) {
    send_error(res, failure(request_id, item));
}

// "true" / "false" (any case), "1" / "0"
bool form_bool(const std::string & value, const char * param) {
    std::string v;
    for (const char c : value) v += char(std::tolower(static_cast<unsigned char>(c)));
    if (v == "true" || v == "1") return true;
    if (v == "false" || v == "0") return false;
    throw ProtocolError(std::string("'") + param + "' must be true or false, got '" + value + "'", param);
}

std::string sse(const json & event) {
    return "data: " + event.dump() + "\n\n";
}

// A place among the model's running requests (Admission), waiting for one while the
// queue has room; null, with HTTP 503 (server_busy) sent, when it is full.
std::string busy_message(const ServedModel & m) {
    return "the server is busy: " + std::to_string(m.admission->max_running()) + " requests of " + m.name +
           " running and " + std::to_string(m.admission->max_queued()) + " waiting; retry later";
}

std::shared_ptr<void> admit(ServedModel & m, httplib::Response * res) {
    if (!m.admission) return std::make_shared<int>(0);
    std::shared_ptr<void> place = m.admission->enter();
    if (!place && res) send_error(*res, ProtocolError(busy_message(m), nullptr, "server_busy", 503));
    return place;
}

// Output of a request read on a streaming response. The first item is read before
// the response starts, so that a failure still gets a proper status code.
struct OpenStream {
    Client *              client;
    std::string           request_id;
    StreamItem            first;
    bool                  first_pending = true;
    std::string           text;  // transcription so far
    std::shared_ptr<void> place; // among the model's running requests, while the response lasts

    StreamItem next() {
        if (first_pending) {
            first_pending = false;
            return std::move(first);
        }
        return client->recv(request_id);
    }
};

// The chunks of a long upload (transcription_chunking), each a request of its own, up
// to max_in_flight of them at once, read in order. A silent chunk is not decoded.
struct ChunkedTranscription {
    Client *                                    client = nullptr;
    std::vector<float>                          pcm;
    int                                         sample_rate = 0;
    std::vector<ChunkSpan>                      spans;
    std::string                                 language;
    int                                         max_in_flight = 1;
    size_t                                      next_submit = 0, next_read = 0;
    std::deque<std::pair<size_t, std::string>>  in_flight; // span index, request id
    std::string                                 text;      // transcript so far
    std::shared_ptr<void>                       place;     // among the model's running requests

    bool done() const { return next_read == spans.size(); }

    // the text of the next chunk; `failed` is set when it failed, and the rest is aborted
    std::string next(std::optional<ProtocolError> & failed) {
        if (!fill(failed)) return "";
        const size_t i = next_read++;
        if (!spans[i].has_speech) return "";
        const std::string id = in_flight.front().second;
        in_flight.pop_front();
        std::string out;
        for (;;) {
            StreamItem item = client->recv(id);
            if (!item.error.empty()) {
                item.error = where(i) + item.error;
                failed = failure(id, item);
                abort();
                return "";
            }
            out += item.data.text;
            if (item.done) break;
        }
        return fill(failed) ? out : "";
    }

    OmniRequest request(size_t i) const {
        OmniRequest request;
        request.inputs.pcm.assign(pcm.begin() + spans[i].start, pcm.begin() + spans[i].end);
        if (!language.empty()) request.params["language"] = language;
        return request;
    }

    std::string where(size_t i) const {
        char text[96];
        std::snprintf(text, sizeof text, "chunk %zu (%.1fs-%.1fs): ", i,
                      double(spans[i].start) / sample_rate, double(spans[i].end) / sample_rate);
        return text;
    }

    void abort() {
        for (const auto & f : in_flight) client->abort(f.second);
        in_flight.clear();
    }

    // Submits chunks in order while fewer than max_in_flight are. When the model refuses one,
    // `failed` is set, the rest is aborted and this is false.
    bool fill(std::optional<ProtocolError> & failed) {
        while (next_submit < spans.size() && int(in_flight.size()) < max_in_flight) {
            if (spans[next_submit].has_speech) {
                try {
                    in_flight.emplace_back(next_submit, client->submit(request(next_submit)));
                } catch (const BadRequest & e) {
                    failed = refusal(where(next_submit) + e.what(), e.param);
                    abort();
                    return false;
                }
            }
            ++next_submit;
        }
        return true;
    }
};

void send_transcript(httplib::Response & res, const std::string & text, const std::string & response_format) {
    if (response_format == "text") {
        res.set_content(text, "text/plain; charset=utf-8");
    } else {
        send_json(res, {{"text", text}});
    }
}

void transcribe_chunks(std::shared_ptr<ChunkedTranscription> st, bool stream, const std::string & response_format,
                       httplib::Response & res) {
    // the first chunk before the response starts, so that a failure still gets a status code
    std::optional<ProtocolError> failed;
    std::string first = st->next(failed);
    if (failed) return send_error(res, *failed);

    if (!stream) {
        append_transcript_part(st->text, first);
        while (!st->done()) {
            const std::string part = st->next(failed);
            if (failed) return send_error(res, *failed);
            append_transcript_part(st->text, part);
        }
        return send_transcript(res, st->text, response_format);
    }

    auto pending = std::make_shared<std::optional<std::string>>(std::move(first));
    res.set_chunked_content_provider("text/event-stream",
        [st, pending](size_t, httplib::DataSink & sink) {
            std::string part;
            std::optional<ProtocolError> failed;
            if (*pending) {
                part = std::move(**pending);
                pending->reset();
            } else {
                part = st->next(failed);
            }
            std::string out;
            if (failed) {
                out = sse({{"type", "error"}, {"error", error_object(*failed)}});
            } else {
                const std::string delta = append_transcript_part(st->text, part);
                if (!delta.empty()) out += sse({{"type", "transcript.text.delta"}, {"delta", delta}});
                if (st->done()) out += sse({{"type", "transcript.text.done"}, {"text", st->text}});
            }
            if (!out.empty() && !sink.write(out.data(), out.size())) return false;
            if (failed || st->done()) sink.done();
            return true;
        },
        [st](bool success) {
            if (!success) st->abort(); // client went away
        });
}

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

    ServedModel *          m      = nullptr;
    Client *               client = nullptr;
    OmniRequest            request;
    std::shared_ptr<ChunkedTranscription> chunks; // of a long upload, instead of `request`
    try {
        Audio audio;
        form.stream = form_bool(field("stream", "false"), "stream");
        form.validate();
        m = pick_model(models, Capability::Transcription, form.model);
        if (!m) throw ProtocolError("no model that transcribes audio is loaded", "model", "model_not_found", 404);
        client = m->client.get();
        try {
            audio = decode_wav(form.file);
        } catch (const std::exception & e) {
            throw ProtocolError(e.what(), "file", "invalid_audio");
        }
        if (audio.sample_rate != int(client->model().sample_rate())) { // TODO: resample
            throw ProtocolError("expected " + std::to_string(client->model().sample_rate()) +
                                " Hz audio, got " + std::to_string(audio.sample_rate), "file", "invalid_audio");
        }
        const double duration = double(audio.samples.size()) / audio.sample_rate;
        if (needs_chunking(duration, m->chunking)) {
            check_total_duration(duration, m->chunking);
            chunks                = std::make_shared<ChunkedTranscription>();
            chunks->client        = client;
            chunks->spans         = plan_audio_chunks(audio.samples, audio.sample_rate, m->chunking);
            chunks->pcm           = std::move(audio.samples);
            chunks->sample_rate   = audio.sample_rate;
            chunks->language      = form.language;
            chunks->max_in_flight = m->chunking.max_concurrent_chunks;
            for (size_t i = 0; i < chunks->spans.size(); ++i) { // all, before the first is transcribed
                if (chunks->spans[i].has_speech) check_request(*m, chunks->request(i), chunks->where(i));
            }
        } else {
            request.inputs.pcm = std::move(audio.samples);
            if (!form.language.empty()) request.params["language"] = form.language;
            check_request(*m, request);
        }
    } catch (const ProtocolError & e) {
        return send_error(res, e);
    }

    std::shared_ptr<void> place = admit(*m, &res);
    if (!place) return;
    if (chunks) {
        chunks->place = std::move(place);
        return transcribe_chunks(chunks, form.stream, form.response_format, res);
    }

    std::string request_id;
    try {
        request_id = client->submit(std::move(request));
    } catch (const BadRequest & e) {
        return send_error(res, refusal(e.what(), e.param));
    }
    auto st = std::make_shared<OpenStream>(OpenStream{client, request_id, {}, true, "", std::move(place)});
    st->first = client->recv(st->request_id);
    if (!st->first.error.empty()) {
        return send_failure(res, st->request_id, st->first);
    }

    if (!form.stream) {
        std::string text;
        for (;;) {
            StreamItem item = st->next();
            if (!item.error.empty()) return send_failure(res, st->request_id, item);
            text += item.data.text;
            if (item.done) break;
        }
        return send_transcript(res, text, form.response_format);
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
                out += item.error.empty()
                           ? sse({{"type", "transcript.text.done"}, {"text", st->text}})
                           : sse({{"type", "error"}, {"error", error_object(failure(st->request_id, item))}});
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

// The model's audio on its way out: at the rate of the response, then in its format.
struct SpeechOutput {
    std::unique_ptr<AudioEncoder> encoder;
    Resampler                     resampler; // from the model's rate to the encoder's

    SpeechOutput(std::unique_ptr<AudioEncoder> enc, int model_rate)
        : encoder(std::move(enc)), resampler(model_rate, encoder->sample_rate()) {}

    std::string encode(const std::vector<float> & pcm, bool last) {
        std::string out = encoder->encode(resampler.process(pcm));
        if (last) out += encoder->encode(resampler.finish()) + encoder->finish();
        return out;
    }
};

void speech(const SpeechService & service, const httplib::Request & req, httplib::Response & res) {
    CreateSpeechRequest body;
    ServedModel * m = nullptr;
    OmniRequest request;
    try {
        body = CreateSpeechRequest::from_json(req.body);
        SpeechService::GenerateRequest built = service.build_generate_request(body);
        m       = built.model;
        request = std::move(built.request);
        check_request(*m, request);
    } catch (const ProtocolError & e) {
        return send_error(res, e);
    }
    const int model_rate = int(m->model->sample_rate());
    Client * client = m->client.get();
    std::shared_ptr<void> place = admit(*m, &res);
    if (!place) return;

    const std::string format = body.response_format;
    // before the request is in: a failure here leaves nothing running
    auto output = std::make_shared<SpeechOutput>(make_audio_encoder(format, body.sample_rate ? body.sample_rate : model_rate), model_rate);
    const int sample_rate = output->encoder->sample_rate();

    std::string request_id;
    try {
        request_id = client->submit(std::move(request));
    } catch (const BadRequest & e) {
        return send_error(res, refusal(e.what(), e.param));
    }
    auto st = std::make_shared<OpenStream>(OpenStream{client, request_id, {}, true, "", std::move(place)});
    res.set_header("X-Request-Id", st->request_id);
    do { // to the first audio: a failure before it still gets a status code
        st->first = client->recv(st->request_id);
    } while (st->first.data.pcm.empty() && !st->first.done);
    if (!st->first.error.empty()) {
        return send_failure(res, st->request_id, st->first);
    }

    auto describe_audio = [&] {
        res.set_header("X-Sample-Rate", std::to_string(sample_rate));
        res.set_header("X-Channels", "1");
        if (format == "wav" || format == "pcm") res.set_header("X-Bit-Depth", "16");
    };

    if (!body.stream) {
        std::vector<float> pcm;
        for (;;) {
            StreamItem item = st->next();
            if (!item.error.empty()) return send_failure(res, st->request_id, item);
            pcm.insert(pcm.end(), item.data.pcm.begin(), item.data.pcm.end());
            if (item.done) break;
        }
        // the length of a complete WAV is known
        std::string bytes = format == "wav" ? encode_wav(resample(pcm, model_rate, sample_rate), sample_rate) : output->encode(pcm, true);
        describe_audio();
        res.set_content(std::move(bytes), audio_content_type(format));
        return;
    }

    // The audio as it is generated: the bytes of the file, or the same bytes in
    // speech.audio.delta events, then speech.audio.done.
    describe_audio();
    res.set_chunked_content_provider(body.sse ? "text/event-stream" : audio_content_type(format),
        [st, output, model_rate, sse_events = body.sse, samples = size_t(0)](size_t, httplib::DataSink & sink) mutable {
            StreamItem  item = st->next();
            std::string bytes;
            if (item.error.empty()) {
                samples += item.data.pcm.size();
                try {
                    bytes = output->encode(item.data.pcm, item.done);
                } catch (const std::exception & e) { // the encoder: the request ends as a failed one does
                    if (!item.done) st->client->abort(st->request_id);
                    item.error      = e.what();
                    item.error_kind = ErrorKind::Internal;
                    item.done       = true;
                }
            }
            std::string out;
            if (!item.error.empty()) {
                const ProtocolError e = failure(st->request_id, item);
                if (!sse_events) return false; // the headers are sent: cut the stream
                out = sse({{"type", "error"}, {"error", error_object(e)}});
            } else if (!sse_events) {
                out = std::move(bytes);
            } else {
                if (!bytes.empty()) out = sse({{"type", "speech.audio.delta"}, {"audio", encode_base64(bytes)}});
                // TODO: usage and finish_reason, once the engine reports them
                if (item.done) {
                    out += sse({{"type", "speech.audio.done"}, {"duration", double(samples) / model_rate}, {"usage", nullptr}});
                }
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
// GET, POST /v1/audio/voices, DELETE /v1/audio/voices/{id}
//

void list_voices(const SpeechService & service, const httplib::Request & req, httplib::Response & res) {
    try {
        send_json(res, service.list_voices(req.get_param_value("model")));
    } catch (const ProtocolError & e) {
        send_error(res, e);
    }
}

void upload_voice(SpeechService & service, const httplib::Request & req, httplib::Response & res) {
    try {
        for (const auto & field : req.form.fields) {
            if (field.first == "name" || field.first == "consent" || field.first == "ref_text") continue;
            throw ProtocolError("this server does not support the field '" + field.first + "'", field.first.c_str(), "unsupported_parameter");
        }
        if (!req.form.has_file("audio_sample")) throw ProtocolError("'audio_sample' is required, a WAV file", "audio_sample");
        VoiceUpload upload;
        upload.name    = req.form.get_field("name");
        upload.consent = req.form.get_field("consent");
        upload.text    = req.form.get_field("ref_text");
        upload.wav     = req.form.get_file("audio_sample").content;
        send_json(res, service.upload_voice(upload));
    } catch (const ProtocolError & e) {
        send_error(res, e);
    }
}

void delete_voice(SpeechService & service, const httplib::Request & req, httplib::Response & res) {
    try {
        send_json(res, service.delete_voice(req.path_params.at("id")));
    } catch (const ProtocolError & e) {
        send_error(res, e);
    }
}

} // namespace

// OpenAI's Realtime transcription over a WebSocket, the part a live microphone needs:
//   client  input_audio_buffer.append {audio: base64 PCM16}, or a binary frame of raw
//           PCM16; input_audio_buffer.commit when the speaker is done; session.update
//   server  transcription_session.created; ...updated, the session as it is (nothing a
//           client sets is applied yet); conversation.item.input_audio_transcription.delta
//           as text is decoded; ...completed with the whole transcript; error
// Every server event has an event_id; an error names the client event it answers. A
// request error (a bad event) leaves the session open; a server error (busy, the model
// failed) ends it, and so does the model's refusal of the request. PCM16 is mono at the
// model's sample rate (session.created says which), not OpenAI's 24 kHz, as the server does
// not resample yet. One utterance per connection.
// With ?progress=true the server also says how far it is, text or not (not OpenAI's):
//   server  vwedjat.input_audio.processed {audio_end_ms}: that much of the session's audio,
//           from its start, is through the model (for a load test to see a server fall behind)
// TODO: several utterances per connection (server VAD), and language / prompt in session.update
void realtime(std::vector<ServedModel> & models, const httplib::Request & req, httplib::ws::WebSocket & ws) {
    std::atomic<uint64_t> next_event{0};
    auto send = [&](json event) { // from this thread and the one below
        event["event_id"] = "event_" + std::to_string(next_event++);
        ws.send(event.dump());
    };
    // `client_event`: the event_id of the client event it answers, if any
    auto error = [](const ProtocolError & e, const std::string & client_event = "") {
        json body = error_object(e);
        if (!client_event.empty()) body["event_id"] = client_event;
        return json{{"type", "error"}, {"error", body}};
    };
    ServedModel * m = pick_model(models, Capability::RealtimeTranscription, req.get_param_value("model"));
    if (!m) {
        send(error(ProtocolError("no model that transcribes live audio is loaded", "model", "model_not_found", 404)));
        ws.close();
        return;
    }
    const auto refuse = [&](const ProtocolError & e) {
        send(error(e));
        ws.close(httplib::ws::CloseStatus::PolicyViolation, "the model refused the request");
    };
    OmniRequest request;
    request.report_progress = req.get_param_value("progress") == "true";
    try {
        check_request(*m, request);
    } catch (const ProtocolError & e) {
        return refuse(e);
    }
    const std::shared_ptr<void> place = admit(*m, nullptr);
    if (!place) {
        send(error(ProtocolError(busy_message(*m), nullptr, "server_busy", 503)));
        ws.close();
        return;
    }
    Client &          client  = *m->client;
    std::string id;
    try {
        id = client.open_session(request);
    } catch (const BadRequest & e) {
        return refuse(refusal(e.what(), e.param));
    }
    const double      rate    = double(m->model->sample_rate());
    const std::string item    = "item_" + id;
    const json        session = {{"model", m->name}, {"input_audio_format", "pcm16"}, {"input_sample_rate", m->model->sample_rate()}};
    send({{"type", "transcription_session.created"}, {"session", session}});

    // text goes out as it is decoded, while audio keeps coming in
    std::thread out([&] {
        std::string text;
        for (;;) {
            const StreamItem it = client.recv(id);
            if (!it.error.empty()) {
                // the session is over: say why, then close, which ends the read below
                send(error(failure(id, it)));
                if (it.error_kind == ErrorKind::BadRequest) {
                    ws.close(httplib::ws::CloseStatus::PolicyViolation, "the model refused the request");
                } else {
                    ws.close(httplib::ws::CloseStatus::InternalError, "the model failed");
                }
                break;
            }
            if (!it.data.text.empty()) {
                text += it.data.text;
                send({{"type", "conversation.item.input_audio_transcription.delta"}, {"item_id", item},
                      {"content_index", 0}, {"delta", it.data.text}});
            }
            if (it.audio_done >= 0) {
                send({{"type", "vwedjat.input_audio.processed"}, {"item_id", item},
                      {"audio_end_ms", double(it.audio_done) * 1e3 / rate}});
            }
            if (it.done) {
                send({{"type", "conversation.item.input_audio_transcription.completed"}, {"item_id", item},
                      {"content_index", 0}, {"transcript", text}});
                break;
            }
        }
    });

    auto append = [&](std::vector<float> pcm) {
        if (pcm.empty()) return;
        StagePayload chunk;
        chunk.pcm = std::move(pcm);
        client.append_session(id, std::move(chunk));
    };
    std::string msg;
    bool committed = false;
    while (!committed) {
        const httplib::ws::ReadResult r = ws.read(msg);
        if (r == httplib::ws::Fail) break;
        std::string client_event;
        try {
            if (r == httplib::ws::Binary) {
                append(decode_pcm16(msg));
                continue;
            }
            if (r != httplib::ws::Text) continue;
            json event;
            try {
                event = json::parse(msg);
            } catch (const std::exception &) {
                throw ProtocolError("an event must be a JSON object", nullptr, "invalid_event");
            }
            if (!event.is_object()) throw ProtocolError("an event must be a JSON object", nullptr, "invalid_event");
            if (event.contains("event_id") && event["event_id"].is_string()) client_event = event["event_id"];
            if (!event.contains("type") || !event["type"].is_string()) {
                throw ProtocolError("'type' is required", "type", "invalid_event");
            }
            const std::string type = event["type"];
            if (type == "input_audio_buffer.append") {
                if (!event.contains("audio") || !event["audio"].is_string()) {
                    throw ProtocolError("'audio' is required: base64 PCM16", "audio", "invalid_event");
                }
                try {
                    append(decode_pcm16(decode_base64(event["audio"].get<std::string>())));
                } catch (const std::exception & e) {
                    throw ProtocolError(e.what(), "audio", "invalid_audio");
                }
            } else if (type == "input_audio_buffer.commit") {
                committed = true;
            } else if (type == "session.update" || type == "transcription_session.update") {
                send({{"type", type == "session.update" ? "session.updated" : "transcription_session.updated"},
                      {"session", session}});
            } else {
                throw ProtocolError("unsupported event type '" + type + "'", "type", "unsupported_event");
            }
        } catch (const ProtocolError & e) {
            send(error(e, client_event));
        } catch (const std::exception & e) {
            send(error(ProtocolError(e.what(), nullptr, "invalid_event"), client_event));
        }
    }
    client.close_session(id); // committed, or the client went away: flush what was sent
    out.join();
    ws.close();
}

void create_app(httplib::Server & app, std::vector<ServedModel> & models, bool enable_metrics,
                std::unique_ptr<SpeakerSampleStore> voices) {
    const auto speech_service = std::make_shared<SpeechService>(models, std::move(voices)); // the routes keep it

    app.set_exception_handler([](const httplib::Request & req, httplib::Response & res, std::exception_ptr ep) {
        std::string what = "unknown error";
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception & e) {
            what = e.what();
        } catch (...) {
        }
        std::fprintf(stderr, "vwedjat: %s %s failed: %s\n", req.method.c_str(), req.path.c_str(), what.c_str());
        send_error(res, ProtocolError("the server failed on this request (the server log has the details)", nullptr,
                                      "internal_error", 500));
    });
    // httplib's own answers (no such route, a malformed request) get a JSON error body too
    app.set_error_handler([](const httplib::Request & req, httplib::Response & res) {
        if (!res.body.empty()) return httplib::Server::HandlerResponse::Unhandled;
        const int status = res.status;
        if (status == 404) {
            send_error(res, ProtocolError("no route " + req.method + " " + req.path, nullptr, "not_found", 404));
        } else {
            send_error(res, ProtocolError(httplib::status_message(status), nullptr,
                                          status < 500 ? "invalid_request" : "internal_error", status));
        }
        return httplib::Server::HandlerResponse::Handled;
    });

    app.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        send_json(res, {{"status", "ok"}});
    });
    app.Get("/v1/models", [&models](const httplib::Request &, httplib::Response & res) {
        json data = json::array();
        for (const auto & m : models) data.push_back(model_card(m.name, *m.model));
        send_json(res, {{"object", "list"}, {"data", data}});
    });
    app.Get("/model_info", [&models](const httplib::Request &, httplib::Response & res) {
        json data = json::array();
        for (const auto & m : models) data.push_back(model_info(m.name, *m.model, m.runner->config()));
        send_json(res, {{"models", data}});
    });
    app.Post("/v1/audio/transcriptions", [&models](const httplib::Request & req, httplib::Response & res) {
        transcriptions(models, req, res);
    });
    app.Post("/v1/audio/speech", [speech_service](const httplib::Request & req, httplib::Response & res) {
        speech(*speech_service, req, res);
    });
    app.Get("/v1/audio/voices", [speech_service](const httplib::Request & req, httplib::Response & res) {
        list_voices(*speech_service, req, res);
    });
    app.Post("/v1/audio/voices", [speech_service](const httplib::Request & req, httplib::Response & res) {
        upload_voice(*speech_service, req, res);
    });
    app.Delete("/v1/audio/voices/:id", [speech_service](const httplib::Request & req, httplib::Response & res) {
        delete_voice(*speech_service, req, res);
    });
    app.Get("/openapi.json", [&models, enable_metrics](const httplib::Request &, httplib::Response & res) {
        send_json(res, openapi_spec(models, enable_metrics));
    });
    app.Get("/docs", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(swagger_page(), "text/html; charset=utf-8");
    });
    app.WebSocket("/v1/realtime", [&models](const httplib::Request & req, httplib::ws::WebSocket & ws) {
        realtime(models, req, ws);
    });
    app.Get("/", [](const httplib::Request &, httplib::Response & res) {
        const std::string_view page = webui_page();
        res.set_content(page.data(), page.size(), "text/html; charset=utf-8");
    });
    if (enable_metrics) {
        app.Get("/metrics", [](const httplib::Request &, httplib::Response & res) {
            res.set_content(metrics::render(), "text/plain; version=0.0.4; charset=utf-8");
        });
    }
    // TODO: /v1/audio/speech/stream (WebSocket)
}

} // namespace vwedjat::serve
