// GET /v1/realtime: live transcription (ASR) and live conversation (S2S) over a WebSocket.
//
// Without a checkpoint: the error when no model that transcribes or converses live is
// served (none, or an offline one); with fake models, the events of a transcription (bad
// events, a session update, the model failing), which flow each model gets, the
// conversation's events, the busy refusal and the abort of a conversation the client leaves.
//
// With VWEDJAT_TEST_NEMOTRON=<.gguf or folder> and VWEDJAT_TEST_NEMOTRON_WAV=<16 kHz WAV>,
// the WAV sent in 100 ms frames gives text before it is committed, and the deltas add up
// to the final transcript (and to VWEDJAT_TEST_NEMOTRON_TEXT when set).

#include <vwedjat/vwedjat.hpp>

#include "serve/admission.hpp"
#include "serve/audio.hpp"
#include "serve/openai_api.hpp"
#include "scheduling/chunked_session.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::serve;
using nlohmann::json;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static std::string base64(const std::string & bytes) {
    static const char * abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (const unsigned char c : bytes) {
        acc = (acc << 8) | c;
        bits += 8;
        while (bits >= 6) out += abc[(acc >> (bits -= 6)) & 63];
    }
    if (bits) out += abc[(acc << (6 - bits)) & 63];
    while (out.size() % 4) out += '=';
    return out;
}

// the server of `models` on a free local port, for the length of `fn(port)`
template <class Fn>
static void with_server(std::vector<ServedModel> & models, Fn fn) {
    httplib::Server app;
    create_app(app, models);
    const int port = app.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread server([&] { app.listen_after_bind(); });
    fn(port);
    app.stop();
    server.join();
}

static json next_event(httplib::ws::WebSocketClient & ws) {
    std::string msg;
    CHECK(ws.read(msg) == httplib::ws::Text);
    return json::parse(msg);
}

// an offline ASR model: transcription only
struct WholeAsrRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> &) override {
        std::vector<ModelRunnerOutput> out;
        for (const auto & item : batch.items) out.push_back({item.id, StagePayload{}, true});
        return out;
    }
};

struct WholeAsrSimpleScheduler : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "whole_asr_simple_scheduler"; }
};

struct WholeAsr : Model {
    const char * arch() const override { return "whole-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return 16000; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {Capability::Transcription}; }
    PipelineConfig pipeline_config() const override { return {{{"asr", SchedulerKind::Simple, SchedulerParams{}, ""}}}; }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<WholeAsrSimpleScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<WholeAsrRunner>();
    }
};

static void expect_refused(std::vector<ServedModel> & models, const std::string & query) {
    with_server(models, [&](int port) {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/realtime" + query);
        CHECK(ws.connect());
        const json event = next_event(ws);
        CHECK(event["type"] == "error" && event["event_id"].is_string());
        CHECK(event["error"]["message"] == "no model that transcribes or converses over live audio is loaded");
        CHECK(event["error"]["type"] == "invalid_request_error" && event["error"]["code"] == "model_not_found");
        CHECK(event["error"]["param"] == "model");
    });
}

static void test_no_model() {
    std::vector<ServedModel> none;
    expect_refused(none, "");

    std::vector<ServedModel> offline(1);
    offline[0].name   = "whole";
    offline[0].model  = std::make_unique<WholeAsr>();
    offline[0].runner = std::make_unique<PipelineRunner>(*offline[0].model);
    offline[0].runner->start();
    offline[0].client = std::make_unique<Client>(*offline[0].runner);
    expect_refused(offline, "?model=whole");
    offline[0].client.reset();
    offline[0].runner->stop();
}

// A live ASR model: "a" per chunk; a sample above 0.9 makes the model fail.
struct LiveRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            for (float x : inputs[i].pcm) {
                if (x > 0.9f) throw std::runtime_error("live: a sample out of range");
            }
            StagePayload text;
            text.text = "a";
            out.push_back({batch.items[i].id, text, false, batch.items[i].pos + int64_t(inputs[i].pcm.size())});
        }
        return out;
    }
};

struct LiveAsrSessionScheduler : SessionScheduler {
    using SessionScheduler::SessionScheduler;
    const char * name() const override { return "live_asr_session_scheduler"; }
};

struct LiveAsr : Model {
    const char * arch() const override { return "live-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return 16000; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {Capability::Transcription, Capability::RealtimeTranscription}; }
    PipelineConfig pipeline_config() const override { return {{{"asr", SchedulerKind::Session, SchedulerParams{}, ""}}}; }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<LiveAsrSessionScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<LiveRunner>();
    }
};

static std::string append_event(float value) {
    return json{{"type", "input_audio_buffer.append"}, {"audio", base64(encode_pcm16(std::vector<float>(1600, value)))}}.dump();
}

// A bad event is answered with an error that names it, and the session goes on; a session
// update is answered with the session as it is; the model failing ends the session.
static void test_events() {
    std::vector<ServedModel> models(1);
    models[0].name   = "live";
    models[0].model  = std::make_unique<LiveAsr>();
    models[0].runner = std::make_unique<PipelineRunner>(*models[0].model);
    models[0].runner->start();
    models[0].client = std::make_unique<Client>(*models[0].runner);
    with_server(models, [](int port) {
        const std::string url = "ws://127.0.0.1:" + std::to_string(port) + "/v1/realtime";
        {
            httplib::ws::WebSocketClient ws(url);
            CHECK(ws.connect());
            json event = next_event(ws);
            CHECK(event["type"] == "transcription_session.created");
            const std::string created_id = event["event_id"];

            CHECK(ws.send(json{{"type", "transcription_session.update"}, {"event_id", "c1"},
                               {"session", {{"input_audio_transcription", {{"language", "vi"}}}}}}.dump()));
            event = next_event(ws);
            CHECK(event["type"] == "transcription_session.updated" && event["event_id"] != created_id);
            CHECK(event["session"]["model"] == "live" && !event["session"].contains("input_audio_transcription"));

            auto expect_error = [&](const std::string & sent, const char * code, const json & param, const char * id) {
                CHECK(ws.send(sent));
                const json e = next_event(ws);
                CHECK(e["type"] == "error" && e["error"]["type"] == "invalid_request_error");
                CHECK(e["error"]["code"] == code && e["error"]["param"] == param);
                CHECK(id ? e["error"]["event_id"] == id : !e["error"].contains("event_id"));
            };
            expect_error("not json", "invalid_event", nullptr, nullptr);
            expect_error(json{{"type", "nope"}, {"event_id", "c2"}}.dump(), "unsupported_event", "type", "c2");
            expect_error(json{{"type", "input_audio_buffer.append"}, {"event_id", "c3"}}.dump(), "invalid_event", "audio", "c3");
            expect_error(json{{"type", "input_audio_buffer.append"}, {"audio", "@@"}}.dump(), "invalid_audio", "audio", nullptr);

            // still a working session
            CHECK(ws.send(append_event(0.1f)));
            CHECK(ws.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
            for (;;) {
                event = next_event(ws);
                if (event["type"] == "conversation.item.input_audio_transcription.completed") break;
                CHECK(event["type"] == "conversation.item.input_audio_transcription.delta");
            }
            CHECK(event["transcript"] == "a");
        }
        {
            // asked for with ?progress=true only (the session above got none): how far the
            // audio is through the model, after the text it gave, and all of it at the end
            httplib::ws::WebSocketClient ws(url + "?progress=true");
            CHECK(ws.connect());
            CHECK(next_event(ws)["type"] == "transcription_session.created");
            CHECK(ws.send(append_event(0.1f)));
            double done_ms = 0;
            std::string kinds;
            for (bool committed = false;;) {
                const json event = next_event(ws);
                if (event["type"] == "conversation.item.input_audio_transcription.completed") break;
                if (event["type"] == "vwedjat.input_audio.processed") {
                    CHECK(event["audio_end_ms"].get<double>() >= done_ms && event.contains("item_id"));
                    done_ms = event["audio_end_ms"];
                    kinds += "p";
                    if (!committed) CHECK(ws.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
                    committed = true;
                } else {
                    CHECK(event["type"] == "conversation.item.input_audio_transcription.delta");
                    kinds += "d";
                }
            }
            CHECK(done_ms == 100.0);                    // 1600 samples at 16 kHz
            CHECK(kinds.rfind("dp", 0) == 0 && kinds.back() == 'p');
        }
        {
            httplib::ws::WebSocketClient ws(url);
            CHECK(ws.connect());
            CHECK(next_event(ws)["type"] == "transcription_session.created");
            CHECK(ws.send(append_event(0.95f)));
            const json e = next_event(ws);
            CHECK(e["type"] == "error" && e["error"]["type"] == "server_error" && e["error"]["code"] == "internal_error");
            CHECK(e["error"]["message"].get<std::string>().find("out of range") == std::string::npos); // in the server log
            std::string msg;
            CHECK(ws.read(msg) == httplib::ws::Fail); // the server closed the session
        }
    });
    models[0].client.reset();
    models[0].runner->stop();
}

// S2S, as Moshi's frames: each whole frame of 4 samples gives them back at half the
// level, with a letter on even frames only; a shorter tail gives nothing. A frame that
// starts above 0.9 makes the model fail, one below -0.9 gives half a character as text.
constexpr int kEchoFrame = 4;

struct EchoRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            StagePayload frame;
            if (item.phase != Phase::Decode && int(inputs[i].pcm.size()) == kEchoFrame) {
                if (inputs[i].pcm[0] > 0.9f) throw std::runtime_error("echo: a sample out of range");
                for (const float x : inputs[i].pcm) frame.pcm.push_back(0.5f * x);
                const int64_t k = item.pos / kEchoFrame;
                if (k % 2 == 0) frame.text = std::string(1, char('a' + k / 2 % 26));
                if (inputs[i].pcm[0] < -0.9f) frame.text = "\xE2";
            }
            const int64_t done = item.phase == Phase::Decode ? 0 : item.pos + int64_t(inputs[i].pcm.size());
            out.push_back({item.id, frame, item.phase == Phase::Decode, done});
        }
        return out;
    }
};

struct EchoS2sSessionScheduler : SessionScheduler {
    using SessionScheduler::SessionScheduler;
    const char * name() const override { return "echo_s2s_session_scheduler"; }

protected:
    bool    is_ready(const Request & r) const override { return chunked_session::is_ready(r, params().chunk); }
    int64_t step_units(const Request & r) const override { return chunked_session::step_units(r, params().chunk); }
};

struct EchoS2s : Model {
    const char * arch() const override { return "echo-s2s"; }
    Task         task() const override { return Task::S2S; }
    uint32_t     sample_rate() const override { return 24000; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override {
        return {Capability::RealtimeConversation};
    }
    PipelineConfig pipeline_config() const override {
        SchedulerParams p;
        p.chunk     = kEchoFrame;
        p.max_slots = 2;
        return {{{"s2s", SchedulerKind::Session, p, ""}}};
    }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<EchoS2sSessionScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<EchoRunner>();
    }
};

static ServedModel serve_model(std::unique_ptr<Model> model, const std::string & name) {
    ServedModel m;
    m.name   = name;
    m.model  = std::move(model);
    m.runner = std::make_unique<PipelineRunner>(*m.model);
    m.runner->start();
    m.client = std::make_unique<Client>(*m.runner);
    return m;
}

static void stop(std::vector<ServedModel> & models) {
    for (auto & m : models) {
        m.client.reset();
        m.runner->stop();
    }
}

static std::string ws_url(int port, const std::string & query = "") {
    return "ws://127.0.0.1:" + std::to_string(port) + "/v1/realtime" + query;
}

// value of a counter of the model, 0 when it has none yet
static double counter(const std::string & name, const std::string & model) {
    for (const auto & s : metrics::snapshot()) {
        if (s.name != name) continue;
        for (const auto & [k, v] : s.labels) {
            if (k == "model" && v == model) return s.value;
        }
    }
    return 0.0;
}

// The conversation's output after the commit: audio, text deltas, transcript; checks the
// event order and that the server closes after response.done.
struct Conversation {
    std::vector<float>       pcm;
    std::string              deltas, transcript;
    std::vector<std::string> errors; // error events on the way
    std::vector<double>      processed_ms; // vwedjat.input_audio.processed, with ?progress=true
};

static Conversation finish_conversation(httplib::ws::WebSocketClient & ws, const std::string & response_id) {
    Conversation c;
    for (;;) {
        const json event = next_event(ws);
        const std::string type = event["type"];
        if (type == "response.output_audio.delta") {
            CHECK(event["response_id"] == response_id);
            const std::vector<float> part = decode_pcm16(decode_base64(event["delta"].get<std::string>()));
            c.pcm.insert(c.pcm.end(), part.begin(), part.end());
        } else if (type == "response.output_audio_transcript.delta") {
            CHECK(!event["delta"].get<std::string>().empty());
            c.deltas += event["delta"].get<std::string>();
        } else if (type == "vwedjat.input_audio.processed") {
            CHECK(event["item_id"].is_string());
            c.processed_ms.push_back(event["audio_end_ms"]);
        } else if (type == "error") {
            c.errors.push_back(event["error"]["message"]);
        } else {
            CHECK(type == "response.output_audio_transcript.done");
            c.transcript = event["transcript"];
            break;
        }
    }
    const json done = next_event(ws);
    CHECK(done["type"] == "response.done");
    CHECK(done["response"]["id"] == response_id && done["response"]["status"] == "completed");
    std::string msg;
    CHECK(ws.read(msg) == httplib::ws::Fail); // the server closes
    return c;
}

static void test_conversation() {
    std::vector<ServedModel> models;
    models.push_back(serve_model(std::make_unique<LiveAsr>(), "live"));
    models.push_back(serve_model(std::make_unique<EchoS2s>(), "echo"));

    with_server(models, [](int port) {
        // without a model: the ASR flow; by name or architecture: the model's own
        {
            httplib::ws::WebSocketClient ws(ws_url(port));
            CHECK(ws.connect());
            CHECK(next_event(ws)["type"] == "transcription_session.created");
        }
        {
            httplib::ws::WebSocketClient ws(ws_url(port, "?model=echo-s2s"));
            CHECK(ws.connect());
            CHECK(next_event(ws)["type"] == "session.created");
        }

        httplib::ws::WebSocketClient ws(ws_url(port, "?model=echo"));
        ws.set_read_timeout(30);
        CHECK(ws.connect());
        const json created = next_event(ws);
        CHECK(created["type"] == "session.created");
        CHECK(created["session"]["model"] == "echo");
        CHECK(created["session"]["input_sample_rate"] == 24000 && created["session"]["output_sample_rate"] == 24000);
        CHECK(created["session"]["input_frame_samples"] == kEchoFrame);
        const json response = next_event(ws);
        CHECK(response["type"] == "response.created" && response["response"]["status"] == "in_progress");
        const std::string response_id = response["response"]["id"];

        // 5 whole frames and a tail of 2, in pieces that do not follow the frames: the
        // first as base64 JSON, the rest binary
        std::vector<float> input;
        for (int i = 0; i < 5 * kEchoFrame + 2; ++i) input.push_back(float(i + 1) / 64.0f * (i % 2 ? 1.0f : -1.0f));
        const std::vector<size_t> cuts = {0, 3, 9, 10, input.size()};
        for (size_t k = 0; k + 1 < cuts.size(); ++k) {
            const std::string pcm = encode_pcm16({input.begin() + std::ptrdiff_t(cuts[k]), input.begin() + std::ptrdiff_t(cuts[k + 1])});
            CHECK(k == 0 ? ws.send(json{{"type", "input_audio_buffer.append"}, {"audio", base64(pcm)}}.dump())
                         : ws.send(pcm.data(), pcm.size()));
        }
        // an unknown event gets an error and the conversation goes on
        CHECK(ws.send(json{{"type", "response.cancel"}}.dump()));
        CHECK(ws.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
        const Conversation c = finish_conversation(ws, response_id);
        CHECK(c.errors.size() == 1 && c.errors[0].find("response.cancel") != std::string::npos);
        std::vector<float> want(input.begin(), input.begin() + 5 * kEchoFrame); // the tail gives nothing
        for (float & x : want) x *= 0.5f;
        CHECK(c.pcm == decode_pcm16(encode_pcm16(want)));
        CHECK(c.deltas == "abc" && c.transcript == c.deltas); // frames 0, 2, 4
        CHECK(c.processed_ms.empty()); // not asked for

        // ?progress=true: how far the input is after each frame's output, and all of it at
        // the end, the tail that gives no output included
        httplib::ws::WebSocketClient asked(ws_url(port, "?model=echo&progress=true"));
        asked.set_read_timeout(30);
        CHECK(asked.connect());
        CHECK(next_event(asked)["type"] == "session.created");
        const std::string asked_id = next_event(asked)["response"]["id"];
        const std::string frame = encode_pcm16(std::vector<float>(kEchoFrame, 0.25f));
        CHECK(asked.send(frame.data(), frame.size()));
        CHECK(next_event(asked)["type"] == "response.output_audio.delta");
        CHECK(next_event(asked)["type"] == "response.output_audio_transcript.delta");
        const json processed = next_event(asked);
        CHECK(processed["type"] == "vwedjat.input_audio.processed");
        CHECK(processed["audio_end_ms"] == kEchoFrame * 1e3 / 24000);
        CHECK(asked.send(frame.data(), frame.size() / 2));
        CHECK(asked.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
        const Conversation p = finish_conversation(asked, asked_id);
        CHECK(p.pcm.empty() && !p.processed_ms.empty());
        CHECK(p.processed_ms.back() == kEchoFrame * 1.5 * 1e3 / 24000);

        // text that is not UTF-8 is repaired, and the conversation goes on
        {
            httplib::ws::WebSocketClient broken(ws_url(port, "?model=echo"));
            broken.set_read_timeout(30);
            CHECK(broken.connect());
            CHECK(next_event(broken)["type"] == "session.created");
            const std::string id  = next_event(broken)["response"]["id"];
            const std::string pcm = encode_pcm16(std::vector<float>(kEchoFrame, -0.95f));
            CHECK(broken.send(pcm.data(), pcm.size()));
            CHECK(broken.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
            const Conversation b = finish_conversation(broken, id);
            CHECK(b.pcm.size() == size_t(kEchoFrame));
            CHECK(b.deltas == "\xEF\xBF\xBD" && b.transcript == b.deltas); // U+FFFD
        }
        // the model fails: an error without its message, then the server closes
        {
            httplib::ws::WebSocketClient failed(ws_url(port, "?model=echo"));
            failed.set_read_timeout(30);
            CHECK(failed.connect());
            CHECK(next_event(failed)["type"] == "session.created");
            CHECK(next_event(failed)["type"] == "response.created");
            const std::string pcm = encode_pcm16(std::vector<float>(kEchoFrame, 0.95f));
            CHECK(failed.send(pcm.data(), pcm.size()));
            const json e = next_event(failed);
            CHECK(e["type"] == "error" && e["error"]["type"] == "server_error" && e["error"]["code"] == "internal_error");
            CHECK(e["error"]["message"].get<std::string>().find("out of range") == std::string::npos);
            std::string msg;
            CHECK(failed.read(msg) == httplib::ws::Fail);
        }
    });
    stop(models);
}

// Conversations take the model's places with no queue: one more is refused at once. A
// client that leaves without a commit aborts its conversation and frees its place.
static void test_busy_and_leave() {
    std::vector<ServedModel> models;
    models.push_back(serve_model(std::make_unique<EchoS2s>(), "echo"));
    models[0].admission = Admission::for_model(models[0].model->pipeline_config(), Task::S2S, 1, 8);
    CHECK(models[0].admission->max_running() == 1 && models[0].admission->max_queued() == 0);
    Admission & admission = *models[0].admission;

    with_server(models, [&](int port) {
        const double aborted = counter("vwedjat_num_aborted_requests_total", "echo-s2s");
        auto first = std::make_unique<httplib::ws::WebSocketClient>(ws_url(port));
        first->set_read_timeout(30);
        CHECK(first->connect());
        CHECK(next_event(*first)["type"] == "session.created");
        CHECK(next_event(*first)["type"] == "response.created");
        const std::string frame = encode_pcm16(std::vector<float>(kEchoFrame, 0.25f));
        CHECK(first->send(frame.data(), frame.size()));
        CHECK(next_event(*first)["type"] == "response.output_audio.delta");

        httplib::ws::WebSocketClient busy(ws_url(port));
        busy.set_read_timeout(30);
        CHECK(busy.connect());
        const json refused = next_event(busy);
        CHECK(refused["type"] == "error");
        CHECK(refused["error"]["message"].get<std::string>().find("busy") != std::string::npos);

        first->close(); // no commit
        first.reset();
        for (int i = 0; i < 5000 && admission.running() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(admission.running() == 0);
        CHECK(counter("vwedjat_num_aborted_requests_total", "echo-s2s") == aborted + 1);

        httplib::ws::WebSocketClient again(ws_url(port));
        again.set_read_timeout(30);
        CHECK(again.connect());
        CHECK(next_event(again)["type"] == "session.created");
        const std::string id = next_event(again)["response"]["id"];
        CHECK(again.send(frame.data(), frame.size()));
        CHECK(again.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
        CHECK(finish_conversation(again, id).pcm.size() == size_t(kEchoFrame));
    });
    stop(models);
}

static void test_nemotron(const char * model_path, const char * wav_path) {
    std::ifstream file(wav_path, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());

    LoadOptions opts;
    opts.device = "CPU";
    std::vector<ServedModel> models(1);
    models[0].name   = "nemotron";
    models[0].model  = load_model(model_path, opts);
    models[0].runner = std::make_unique<PipelineRunner>(*models[0].model);
    models[0].runner->start();
    models[0].client = std::make_unique<Client>(*models[0].runner);
    CHECK(audio.sample_rate == int(models[0].model->sample_rate()));

    with_server(models, [&](int port) {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/realtime?model=nemotron");
        ws.set_read_timeout(120);
        CHECK(ws.connect());
        json event = next_event(ws);
        CHECK(event["type"] == "transcription_session.created");
        CHECK(event["session"]["input_sample_rate"] == audio.sample_rate);

        // 100 ms frames: the first as base64 JSON, the rest as binary PCM16
        const size_t frame = size_t(audio.sample_rate) / 10;
        for (size_t i = 0; i < audio.samples.size(); i += frame) {
            const std::vector<float> part(audio.samples.begin() + std::ptrdiff_t(i),
                                          audio.samples.begin() + std::ptrdiff_t(std::min(audio.samples.size(), i + frame)));
            const std::string pcm = encode_pcm16(part);
            CHECK(i == 0 ? ws.send(json{{"type", "input_audio_buffer.append"}, {"audio", base64(pcm)}}.dump())
                         : ws.send(pcm.data(), pcm.size()));
        }
        // text arrives while the stream is still open
        std::string deltas;
        event = next_event(ws);
        CHECK(event["type"] == "conversation.item.input_audio_transcription.delta");
        deltas += event["delta"].get<std::string>();

        CHECK(ws.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
        for (;;) {
            event = next_event(ws);
            if (event["type"] == "conversation.item.input_audio_transcription.delta") {
                deltas += event["delta"].get<std::string>();
                continue;
            }
            CHECK(event["type"] == "conversation.item.input_audio_transcription.completed");
            break;
        }
        const std::string transcript = event["transcript"];
        std::printf("realtime: %s\n", transcript.c_str());
        CHECK(transcript == deltas);
        if (const char * expected = std::getenv("VWEDJAT_TEST_NEMOTRON_TEXT")) CHECK(transcript == expected);
    });
    models[0].client.reset();
    models[0].runner->stop();
}

int main() {
    test_no_model();
    test_events();
    test_conversation();
    test_busy_and_leave();
    const char * model = std::getenv("VWEDJAT_TEST_NEMOTRON");
    const char * wav   = std::getenv("VWEDJAT_TEST_NEMOTRON_WAV");
    if (model && wav) {
        init_backends();
        test_nemotron(model, wav);
    } else {
        std::printf("skipped the live transcription (set VWEDJAT_TEST_NEMOTRON and VWEDJAT_TEST_NEMOTRON_WAV)\n");
    }
    std::printf("test_realtime: ok\n");
    return 0;
}
