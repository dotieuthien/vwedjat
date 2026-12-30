// GET /v1/realtime: live transcription over a WebSocket. Without a checkpoint, the error
// when no model that transcribes live audio is served (none, or an offline one). With VWEDJAT_TEST_NEMOTRON=<.gguf or folder> and
// VWEDJAT_TEST_NEMOTRON_WAV=<16 kHz WAV>, the WAV sent in 100 ms frames gives text before
// it is committed, and the deltas add up to the final transcript (and to
// VWEDJAT_TEST_NEMOTRON_TEXT when set).

#include <vwedjat/vwedjat.hpp>

#include "serve/audio.hpp"
#include "serve/openai_api.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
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
    ModelCapabilities capabilities() const override { return {true, false, false}; }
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
        CHECK(event["error"]["message"] == "no model that transcribes live audio is loaded");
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

// A live ASR model: per chunk "a", or the request's "language" when it has one; a sample
// above 0.9 makes the model fail.
struct LiveRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            for (float x : inputs[i].pcm) {
                if (x > 0.9f) throw std::runtime_error("live: a sample out of range");
            }
            const std::string * language = batch.items[i].param("language");
            StagePayload text;
            text.text = language ? *language : "a";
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
    ModelCapabilities capabilities() const override { return {true, true, false}; }
    std::string check_param(const std::string & name, const std::string & value) const override { // any language but "xx"
        return name == "language" && value == "xx" ? "live has no language 'xx'" : "";
    }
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
// update is answered with the session as it is, and sets the language the model gets, until
// audio has been sent; the model failing ends the session.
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
            CHECK(event["session"]["model"] == "live" && event["session"]["input_audio_transcription"]["language"] == "vi");

            auto expect_error = [&](const std::string & sent, const char * code, const json & param, const char * id) {
                CHECK(ws.send(sent));
                json e = next_event(ws);
                while (e["type"] == "conversation.item.input_audio_transcription.delta") e = next_event(ws); // text on its way
                CHECK(e["type"] == "error" && e["error"]["type"] == "invalid_request_error");
                CHECK(e["error"]["code"] == code && e["error"]["param"] == param);
                CHECK(id ? e["error"]["event_id"] == id : !e["error"].contains("event_id"));
            };
            expect_error("not json", "invalid_event", nullptr, nullptr);
            expect_error(json{{"type", "nope"}, {"event_id", "c2"}}.dump(), "unsupported_event", "type", "c2");
            expect_error(json{{"type", "input_audio_buffer.append"}, {"event_id", "c3"}}.dump(), "invalid_event", "audio", "c3");
            expect_error(json{{"type", "input_audio_buffer.append"}, {"audio", "@@"}}.dump(), "invalid_audio", "audio", nullptr);
            auto language_update = [](const json & language) {
                return json{{"type", "session.update"}, {"event_id", "c4"},
                            {"session", {{"audio", {{"input", {{"transcription", {{"language", language}}}}}}}}}}.dump();
            };
            expect_error(language_update(7), "invalid_event", "language", "c4");
            expect_error(language_update("xx"), "invalid_value", "language", "c4"); // not one the model has
            // nothing of a refused update is applied: a good language beside a bad one, two that differ
            for (const json & other : {json(7), json("fr")}) {
                expect_error(json{{"type", "session.update"}, {"event_id", "c5"},
                                  {"session", {{"audio", {{"input", {{"transcription", {{"language", "en"}}}}}}},
                                               {"input_audio_transcription", {{"language", other}}}}}}.dump(),
                             "invalid_event", "language", "c5");
            }
            CHECK(ws.send(json{{"type", "session.update"}, {"session", json::object()}}.dump()));
            event = next_event(ws);
            CHECK(event["type"] == "session.updated" && event["session"]["input_audio_transcription"]["language"] == "vi");

            // still a working session; before its audio the language can change
            CHECK(ws.send(language_update("en")));
            event = next_event(ws);
            CHECK(event["type"] == "session.updated" && event["session"]["input_audio_transcription"]["language"] == "en");
            CHECK(ws.send(append_event(0.1f)));
            // after it, not: the same language again is no change
            expect_error(language_update("vi"), "cannot_update_language", "language", "c4");
            expect_error(language_update(nullptr), "cannot_update_language", "language", "c4");
            CHECK(ws.send(language_update("en")));
            event = next_event(ws);
            for (; event["type"] != "session.updated"; event = next_event(ws)) { // a delta may come first
                CHECK(event["type"] == "conversation.item.input_audio_transcription.delta");
            }
            CHECK(event["session"]["input_audio_transcription"]["language"] == "en");
            CHECK(ws.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
            for (;;) {
                event = next_event(ws);
                if (event["type"] == "conversation.item.input_audio_transcription.completed") break;
                CHECK(event["type"] == "conversation.item.input_audio_transcription.delta");
            }
            CHECK(event["transcript"] == "en"); // the model had the session's language
        }
        // no language: the request has none; a language taken back before the audio, too
        for (bool taken_back : {false, true}) {
            httplib::ws::WebSocketClient ws(url);
            CHECK(ws.connect());
            CHECK(next_event(ws)["type"] == "transcription_session.created");
            if (taken_back) {
                for (const json & language : {json("vi"), json(nullptr)}) {
                    CHECK(ws.send(json{{"type", "session.update"},
                                       {"session", {{"audio", {{"input", {{"transcription", {{"language", language}}}}}}}}}}.dump()));
                    const json event = next_event(ws);
                    CHECK(event["type"] == "session.updated");
                    CHECK(event["session"].contains("input_audio_transcription") == language.is_string());
                }
            }
            CHECK(ws.send(append_event(0.1f)));
            CHECK(ws.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
            json event;
            for (;;) {
                event = next_event(ws);
                if (event["type"] == "conversation.item.input_audio_transcription.completed") break;
                CHECK(event["type"] == "conversation.item.input_audio_transcription.delta");
            }
            CHECK(event["transcript"] == "a");
        }
        // committed without audio: an empty transcript
        {
            httplib::ws::WebSocketClient ws(url);
            CHECK(ws.connect());
            CHECK(next_event(ws)["type"] == "transcription_session.created");
            CHECK(ws.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
            const json event = next_event(ws);
            CHECK(event["type"] == "conversation.item.input_audio_transcription.completed" && event["transcript"] == "");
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
