#include "serve/openai_api.hpp"

#include "serve/audio.hpp"
#include "serve/openapi.hpp"
#include "serve/protocol.hpp"
#include "serve/webui.hpp"

#include <vwedjat/metrics.hpp>

#include <httplib.h>

#include <atomic>
#include <cctype>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

// JSON text of a body or an event. A model's text may hold an incomplete character (a
// token can be part of one), on which a plain dump() throws, and in the thread that sends
// a live session's output that would end the server: the bad bytes become U+FFFD.
std::string to_text(const json & body) {
    return body.dump(-1, ' ', false, json::error_handler_t::replace);
}

void send_json(httplib::Response & res, const json & body, int status = 200) {
    res.status = status;
    res.set_content(to_text(body), "application/json");
}

void send_error(httplib::Response & res, const ProtocolError & e) {
    if (e.status == 503) res.set_header("Retry-After", "1");
    send_json(res, error_response(e), e.status);
}

// What the client is told of a request that failed in the engine. The model's own
// message stays in the server log: it can hold paths and library internals.
ProtocolError failure(const std::string & request_id, const std::string & error, ErrorKind kind) {
    switch (kind) {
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

void send_failure(httplib::Response & res, const std::string & request_id, const StreamItem & item) {
    send_error(res, failure(request_id, item.error, item.error_kind));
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
    return "data: " + to_text(event) + "\n\n";
}

// The model named in the request (by its served name or its architecture) when it
// declares this capability, otherwise the first one that does, so clients sending
// "whisper-1" or "tts-1" still work.
ServedModel * pick_model(std::vector<ServedModel> & models, Capability capability,
                         const std::string & name) {
    ServedModel * first = nullptr;
    for (auto & m : models) {
        if (!m.model->capabilities().supports(capability)) continue;
        if (name == m.name || name == m.model->arch()) return &m;
        if (!first) first = &m;
    }
    return first;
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
        fill();
        const size_t i = next_read++;
        if (!spans[i].has_speech) return "";
        const std::string id = in_flight.front().second;
        in_flight.pop_front();
        std::string out;
        for (;;) {
            StreamItem item = client->recv(id);
            if (!item.error.empty()) {
                char where[96];
                std::snprintf(where, sizeof where, "chunk %zu (%.1fs-%.1fs): ", i,
                              double(spans[i].start) / sample_rate, double(spans[i].end) / sample_rate);
                failed = failure(id, where + item.error, item.error_kind);
                abort();
                return "";
            }
            out += item.data.text;
            if (item.done) break;
        }
        fill();
        return out;
    }

    void abort() {
        for (const auto & f : in_flight) client->abort(f.second);
        in_flight.clear();
    }

    // submits chunks in order while fewer than max_in_flight are
    void fill() {
        while (next_submit < spans.size() && int(in_flight.size()) < max_in_flight) {
            const ChunkSpan & s = spans[next_submit];
            if (s.has_speech) {
                OmniRequest request;
                request.inputs.pcm.assign(pcm.begin() + s.start, pcm.begin() + s.end);
                if (!language.empty()) request.params["language"] = language;
                in_flight.emplace_back(next_submit, client->submit(std::move(request)));
            }
            ++next_submit;
        }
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
    Audio                  audio;
    std::vector<ChunkSpan> spans;
    try {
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
            spans = plan_audio_chunks(audio.samples, audio.sample_rate, m->chunking);
        }
    } catch (const ProtocolError & e) {
        return send_error(res, e);
    }

    std::shared_ptr<void> place = admit(*m, &res);
    if (!place) return;
    if (!spans.empty()) {
        auto st           = std::make_shared<ChunkedTranscription>();
        st->client        = client;
        st->pcm           = std::move(audio.samples);
        st->sample_rate   = audio.sample_rate;
        st->spans         = std::move(spans);
        st->language      = form.language;
        st->max_in_flight = m->chunking.max_concurrent_chunks;
        st->place         = std::move(place);
        return transcribe_chunks(st, form.stream, form.response_format, res);
    }

    OmniRequest request;
    request.inputs.pcm = std::move(audio.samples);
    if (!form.language.empty()) request.params["language"] = form.language;
    auto st = std::make_shared<OpenStream>(OpenStream{client, client->submit(std::move(request)), {}, true, "", std::move(place)});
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
                           : sse({{"type", "error"}, {"error", error_object(failure(st->request_id, item.error, item.error_kind))}});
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
    ServedModel * m = nullptr;
    try {
        body = CreateSpeechRequest::from_json(req.body);
        m    = pick_model(models, Capability::Speech, body.model);
        if (!m) throw ProtocolError("no model that speaks text is loaded", "model", "model_not_found", 404);
    } catch (const ProtocolError & e) {
        return send_error(res, e);
    }
    Client * client = m->client.get();
    std::shared_ptr<void> place = admit(*m, &res);
    if (!place) return;

    OmniRequest request;
    request.inputs.text = body.input;
    if (!body.voice.empty()) request.params["voice"] = body.voice;
    auto st = std::make_shared<OpenStream>(OpenStream{client, client->submit(std::move(request)), {}, true, "", std::move(place)});
    st->first = client->recv(st->request_id);
    if (!st->first.error.empty()) {
        return send_failure(res, st->request_id, st->first);
    }
    const int sample_rate = int(client->model().sample_rate());

    if (!body.stream) {
        std::vector<float> pcm;
        for (;;) {
            StreamItem item = st->next();
            if (!item.error.empty()) return send_failure(res, st->request_id, item);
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
            if (!item.error.empty()) { // headers are sent: log it and cut the stream
                failure(st->request_id, item.error, item.error_kind);
                return false;
            }
            const std::string bytes = encode_pcm16(item.data.pcm);
            if (!bytes.empty() && !sink.write(bytes.data(), bytes.size())) return false;
            if (item.done) sink.done();
            return true;
        },
        [st](bool success) {
            if (!success) st->client->abort(st->request_id);
        });
}

// GET /v1/realtime: a WebSocket with OpenAI Realtime events. The model's capability picks
// the flow: live transcription (realtime) or a live conversation (conversation). Audio
// in is mono PCM16 at the model's sample rate (session.created says which), not OpenAI's
// 24 kHz, as the server does not resample yet. Every server event has an event_id; an
// error names the client event it answers. A request error (a bad event) leaves the
// session open; a server error (busy, the model failed) ends it.
class RealtimeSocket {
public:
    explicit RealtimeSocket(httplib::ws::WebSocket & ws) : ws_(ws) {}

    httplib::ws::WebSocket & ws() { return ws_; }

    void send(json event) { // from the reading thread and the one sending the output
        event["event_id"] = "event_" + std::to_string(next_event_++);
        ws_.send(to_text(event));
    }

    // `client_event`: the event_id of the client event it answers, if any
    static json error(const ProtocolError & e, const std::string & client_event = "") {
        json body = error_object(e);
        if (!client_event.empty()) body["event_id"] = client_event;
        return json{{"type", "error"}, {"error", body}};
    }

private:
    httplib::ws::WebSocket & ws_;
    std::atomic<uint64_t>    next_event_{0};
};

// Reads the client's audio, input_audio_buffer.append {audio: base64 PCM16} or a binary
// frame of raw PCM16, and hands it to `append`; session.update gets `session` as it is
// (nothing a client sets is applied yet). Returns true at input_audio_buffer.commit,
// false when the connection ends first. A bad event gets an error and is skipped.
// TODO: end the session of a client that vanished without closing (a dropped network). It
// holds its place until httplib's read timeout (300 s), and a conversation has no queue to
// wait in. A shorter ws.set_read_timeout() with more frequent pings does it, as a pong
// restarts the timeout; set_websocket_max_missed_pongs() does not: pongs count only while
// the server reads, so it would cut a session still sending its output after the commit.
bool read_audio(RealtimeSocket & rt, const json & session, const std::function<void(std::vector<float>)> & on_audio) {
    auto append = [&](std::vector<float> pcm) {
        if (!pcm.empty()) on_audio(std::move(pcm));
    };
    std::string msg;
    for (;;) {
        const httplib::ws::ReadResult r = rt.ws().read(msg);
        if (r == httplib::ws::Fail) return false;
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
                return true;
            } else if (type == "session.update" || type == "transcription_session.update") {
                rt.send({{"type", type == "session.update" ? "session.updated" : "transcription_session.updated"},
                         {"session", session}});
            } else {
                throw ProtocolError("unsupported event type '" + type + "'", "type", "unsupported_event");
            }
        } catch (const ProtocolError & e) {
            rt.send(RealtimeSocket::error(e, client_event));
        } catch (const std::exception & e) {
            rt.send(RealtimeSocket::error(ProtocolError(e.what(), nullptr, "invalid_event"), client_event));
        }
    }
}

// Live transcription, the part of OpenAI's Realtime transcription a live microphone needs:
//   client  input_audio_buffer.append, or binary PCM16; input_audio_buffer.commit when
//           the speaker is done; session.update
//   server  transcription_session.created; ...updated, the session as it is;
//           conversation.item.input_audio_transcription.delta as text is decoded;
//           ...completed with the whole transcript; error
// With ?progress=true the server also says how far it is, text or not (not OpenAI's):
//   server  vwedjat.input_audio.processed {audio_end_ms}: that much of the session's audio,
//           from its start, is through the model (for a load test to see a server fall behind)
// One utterance per connection.
// TODO: several utterances per connection (server VAD), and language / prompt in session.update
void transcribe_live(ServedModel & m, RealtimeSocket & rt, bool report_progress) {
    const std::shared_ptr<void> place = admit(m, nullptr);
    if (!place) {
        rt.send(RealtimeSocket::error(ProtocolError(busy_message(m), nullptr, "server_busy", 503)));
        rt.ws().close();
        return;
    }
    Client &          client  = *m.client;
    OmniRequest request;
    request.report_progress   = report_progress;
    const std::string id      = client.open_session(request);
    const double      rate    = double(m.model->sample_rate());
    const std::string item    = "item_" + id;
    const json        session = {{"model", m.name}, {"input_audio_format", "pcm16"}, {"input_sample_rate", m.model->sample_rate()}};
    rt.send({{"type", "transcription_session.created"}, {"session", session}});

    // text goes out as it is decoded, while audio keeps coming in
    std::thread out([&] {
        std::string text;
        for (;;) {
            const StreamItem it = client.recv(id);
            if (!it.error.empty()) {
                // the session is over: say why, then close, which ends the read below
                rt.send(RealtimeSocket::error(failure(id, it.error, it.error_kind)));
                rt.ws().close(httplib::ws::CloseStatus::InternalError, "the model failed");
                break;
            }
            if (!it.data.text.empty()) {
                text += it.data.text;
                rt.send({{"type", "conversation.item.input_audio_transcription.delta"}, {"item_id", item},
                         {"content_index", 0}, {"delta", it.data.text}});
            }
            if (it.audio_done >= 0) {
                rt.send({{"type", "vwedjat.input_audio.processed"}, {"item_id", item},
                         {"audio_end_ms", double(it.audio_done) * 1e3 / rate}});
            }
            if (it.done) {
                rt.send({{"type", "conversation.item.input_audio_transcription.completed"}, {"item_id", item},
                         {"content_index", 0}, {"transcript", text}});
                break;
            }
        }
    });

    read_audio(rt, session, [&](std::vector<float> pcm) {
        StagePayload chunk;
        chunk.pcm = std::move(pcm);
        client.append_session(id, std::move(chunk));
    });
    client.close_session(id); // committed, or the client went away: flush what was sent
    out.join();
    rt.ws().close();
}

// Live conversation, full duplex: the user's audio streams in, silence included, and
// the assistant's audio and text stream out frame by frame, for the whole connection.
//   client  input_audio_buffer.append, or binary PCM16; input_audio_buffer.commit ends
//           the conversation; session.update
//   server  session.created; response.created; per frame response.output_audio.delta
//           (base64 PCM16) and, when the frame has text, response.output_audio_transcript.delta;
//           at the end response.output_audio_transcript.done, response.done; error
// With ?progress=true also vwedjat.input_audio.processed, as in transcribe_live(), after
// the output it comes with.
// The conversation is one response that lasts as long as the connection.
// TODO: when the model runs slower than real time, input piles up and the delay grows
// without bound; drop audio or end the conversation past a limit.
void converse(ServedModel & m, RealtimeSocket & rt, bool report_progress) {
    const std::shared_ptr<void> place = admit(m, nullptr);
    if (!place) {
        rt.send(RealtimeSocket::error(ProtocolError(busy_message(m), nullptr, "server_busy", 503)));
        rt.ws().close();
        return;
    }
    Client &          client   = *m.client;
    OmniRequest request;
    request.report_progress    = report_progress;
    const std::string id       = client.open_session(request);
    const std::string response = "resp_" + id;
    const std::string item     = "item_" + id;
    const int         rate     = int(m.model->sample_rate());
    const json        session  = {{"type", "realtime"}, {"model", m.name}, {"input_audio_format", "pcm16"},
                                  {"output_audio_format", "pcm16"}, {"input_sample_rate", rate}, {"output_sample_rate", rate},
                                  {"input_frame_samples", m.runner->config().stages.front().params.chunk}};
    rt.send({{"type", "session.created"}, {"session", session}});
    rt.send({{"type", "response.created"}, {"response", {{"id", response}, {"status", "in_progress"}}}});
    const json part = {{"response_id", response}, {"item_id", item}, {"output_index", 0}, {"content_index", 0}};

    std::atomic<bool> gone{false}; // the client left without a commit
    std::thread out([&] {
        std::string transcript;
        for (;;) {
            const StreamItem it = client.recv(id);
            if (!it.error.empty()) {
                if (!gone) {
                    // a failed conversation cannot go on: say why, then close, which ends the read below
                    rt.send(RealtimeSocket::error(failure(id, it.error, it.error_kind)));
                    rt.ws().close(httplib::ws::CloseStatus::InternalError, "the model failed");
                }
                break;
            }
            if (!it.data.pcm.empty()) {
                json event = part;
                event["type"]  = "response.output_audio.delta";
                event["delta"] = encode_base64(encode_pcm16(it.data.pcm));
                rt.send(event);
            }
            if (!it.data.text.empty()) {
                transcript += it.data.text;
                json event = part;
                event["type"]  = "response.output_audio_transcript.delta";
                event["delta"] = it.data.text;
                rt.send(event);
            }
            if (it.audio_done >= 0) {
                rt.send({{"type", "vwedjat.input_audio.processed"}, {"item_id", item},
                         {"audio_end_ms", double(it.audio_done) * 1e3 / rate}});
            }
            if (it.done) {
                json event = part;
                event["type"]       = "response.output_audio_transcript.done";
                event["transcript"] = transcript;
                rt.send(event);
                rt.send({{"type", "response.done"}, {"response", {{"id", response}, {"status", "completed"}}}});
                break;
            }
        }
    });

    const bool committed = read_audio(rt, session, [&](std::vector<float> pcm) {
        StagePayload chunk;
        chunk.pcm = std::move(pcm);
        client.append_session(id, std::move(chunk));
    });
    // Committed: the rest of the conversation goes out. Gone: nobody listens, so the
    // request stops now and its slots free up.
    if (committed) {
        client.close_session(id);
    } else {
        gone = true;
        client.abort(id);
    }
    out.join();
    rt.ws().close();
}

// The model named, if it transcribes or converses live; otherwise the first that
// transcribes live, then the first that converses.
ServedModel * pick_realtime_model(std::vector<ServedModel> & models, const std::string & name) {
    for (auto & m : models) {
        const ModelCapabilities c = m.model->capabilities();
        if (name != m.name && name != m.model->arch()) continue;
        if (c.supports(Capability::RealtimeTranscription) || c.supports(Capability::RealtimeConversation)) return &m;
    }
    ServedModel * live = pick_model(models, Capability::RealtimeTranscription, name);
    return live ? live : pick_model(models, Capability::RealtimeConversation, name);
}

void realtime(std::vector<ServedModel> & models, const httplib::Request & req, httplib::ws::WebSocket & ws) {
    RealtimeSocket rt(ws);
    ServedModel *  m = pick_realtime_model(models, req.get_param_value("model"));
    if (!m) {
        rt.send(RealtimeSocket::error(
            ProtocolError("no model that transcribes or converses over live audio is loaded", "model", "model_not_found", 404)));
        ws.close();
        return;
    }
    const bool report_progress = req.get_param_value("progress") == "true";
    if (m->model->capabilities().supports(Capability::RealtimeConversation)) converse(*m, rt, report_progress);
    else transcribe_live(*m, rt, report_progress);
}

} // namespace

void create_app(httplib::Server & app, std::vector<ServedModel> & models, bool enable_metrics) {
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
    app.Post("/v1/audio/speech", [&models](const httplib::Request & req, httplib::Response & res) {
        speech(models, req, res);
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
    // TODO: /v1/audio/speech/stream (WebSocket), /v1/audio/voices
}

} // namespace vwedjat::serve
