// POST /v1/audio/speech and GET /v1/audio/voices: complete audio, raw and SSE streams,
// the voice and the sampling fields down to the model's runner, and the refusal of what
// the server or the model does not support.

#include <vwedjat/vwedjat.hpp>

#include "serve/audio.hpp"
#include "serve/openai_api.hpp"
#include "serve/protocol.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::serve;
using nlohmann::json;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

constexpr int kRate = 24000;

static std::mutex    g_mu;
static RequestParams g_params; // what the runner was given for the last request

// Text in, a quarter of a second of audio per letter, one letter a step. A '!' fails.
struct SpellerRunner : ModelRunner {
    std::map<RequestId, std::string> left; // by request

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            std::string & text = left[item.id];
            if (item.phase == Phase::Prefill) {
                text += inputs[i].text;
                std::lock_guard<std::mutex> lock(g_mu);
                g_params = *item.params;
                out.push_back({item.id, {}, false});
                continue;
            }
            const char c = text.front();
            text.erase(0, 1);
            if (c == '!') throw std::runtime_error("speller: cannot open /secret/kernel.bin");
            StagePayload audio;
            audio.pcm.assign(kRate / 4, 0.5f);
            out.push_back({item.id, audio, text.empty()});
        }
        return out;
    }
};

struct SpellerTtsOmniScheduler : OmniScheduler {
    using OmniScheduler::OmniScheduler;
    const char * name() const override { return "speller_tts_omni_scheduler"; }
};

struct Speller : Model {
    const char *      arch() const override { return "speller"; }
    Task              task() const override { return Task::TTS; }
    uint32_t          sample_rate() const override { return kRate; }
    std::string       describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {false, false, true}; }
    SpeechSupport     speech_support() const override { return support; }
    PipelineConfig    pipeline_config() const override { return {{{"tts", SchedulerKind::Omni, SchedulerParams{}, ""}}}; }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<SpellerTtsOmniScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<SpellerRunner>();
    }

    SpeechSupport support;
};

static ServedModel serve_speller(const char * name, SpeechSupport support) {
    ServedModel m;
    auto model     = std::make_unique<Speller>();
    model->support = std::move(support);
    m.name   = name;
    m.model  = std::move(model);
    m.runner = std::make_unique<PipelineRunner>(*m.model);
    m.runner->start();
    m.client = std::make_unique<Client>(*m.runner);
    return m;
}

// the JSON of every "data:" line
static std::vector<json> events(const std::string & body) {
    std::vector<json> out;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t end = body.find("\n\n", pos);
        CHECK(end != std::string::npos && body.compare(pos, 6, "data: ") == 0);
        out.push_back(json::parse(body.substr(pos + 6, end - pos - 6)));
        pos = end + 2;
    }
    return out;
}

int main() {
    std::vector<ServedModel> models;
    models.push_back(serve_speller("plain", {}));
    models.push_back(serve_speller("voiced", {{"lan", "minh"}, {"seed", "temperature", "top_p", "top_k"}}));

    httplib::Server app;
    create_app(app, models);
    const int port = app.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread server([&] { app.listen_after_bind(); });
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30);

    auto speak = [&](const json & body) { return cli.Post("/v1/audio/speech", body.dump(), "application/json"); };
    auto refused = [&](const json & body, const char * code, const char * param) {
        const auto r = speak(body);
        CHECK(r);
        const json error = json::parse(r->body).at("error");
        if (r->status != 400 || error.at("code") != code || error.at("param") != param) {
            std::fprintf(stderr, "%s: expected 400 %s %s, got %d %s\n", body.dump().substr(0, 200).c_str(), code, param, r->status,
                         error.dump().c_str());
            std::exit(1);
        }
        return error.at("message").get<std::string>();
    };
    auto params = [] {
        std::lock_guard<std::mutex> lock(g_mu);
        return g_params;
    };

    // a complete file, WAV unless asked otherwise
    const std::string pcm = encode_pcm16(std::vector<float>(3 * kRate / 4, 0.5f));
    {
        const auto r = speak({{"input", "abc"}});
        CHECK(r && r->status == 200);
        CHECK(r->get_header_value("Content-Type") == "audio/wav");
        CHECK(r->get_header_value("X-Sample-Rate") == "24000");
        CHECK(r->get_header_value("X-Channels") == "1" && r->get_header_value("X-Bit-Depth") == "16");
        CHECK(!r->get_header_value("X-Request-Id").empty());
        CHECK(r->body.size() == 44 + pcm.size() && r->body.substr(44) == pcm);
        CHECK(params().empty()); // nothing asked: the model's own defaults
        const auto raw = speak({{"input", "abc"}, {"response_format", "pcm"}});
        CHECK(raw && raw->status == 200 && raw->get_header_value("Content-Type") == "audio/pcm" && raw->body == pcm);
    }
    // streamed: the same samples, a WAV after a header that does not know its length
    {
        const auto wav = speak({{"input", "abc"}, {"stream", true}});
        CHECK(wav && wav->status == 200 && wav->get_header_value("Content-Type") == "audio/wav");
        CHECK(wav->get_header_value("Transfer-Encoding") == "chunked");
        CHECK(wav->body == wav_stream_header(kRate) + pcm);
        CHECK(decode_wav(wav->body).samples.size() == size_t(3 * kRate / 4));
        const auto raw = speak({{"input", "abc"}, {"stream", true}, {"response_format", "pcm"}});
        CHECK(raw && raw->status == 200 && raw->get_header_value("Content-Type") == "audio/pcm" && raw->body == pcm);
        CHECK(raw->get_header_value("X-Sample-Rate") == "24000");
    }
    // as events: the deltas together are the streamed file
    for (const char * format : {"wav", "pcm"}) {
        const auto r = speak({{"input", "abc"}, {"stream_format", "sse"}, {"response_format", format}});
        CHECK(r && r->status == 200 && r->get_header_value("Content-Type") == "text/event-stream");
        const std::vector<json> got = events(r->body);
        CHECK(got.size() == 4);
        std::string bytes;
        for (size_t i = 0; i < 3; ++i) {
            CHECK(got[i].at("type") == "speech.audio.delta");
            bytes += decode_base64(got[i].at("audio").get<std::string>());
        }
        CHECK(bytes == (format == std::string("wav") ? wav_stream_header(kRate) : "") + pcm);
        CHECK(got[3].at("type") == "speech.audio.done" && got[3].at("duration") == 0.75 && got[3].at("usage").is_null());
    }

    // failures: a status before the first audio; after it a cut stream, or an error event.
    // The model's own message stays in the log.
    for (const char * format : {"audio", "sse"}) {
        const auto r = speak({{"input", "!"}, {"stream", true}, {"stream_format", format}});
        CHECK(r && r->status == 500 && !r->get_header_value("X-Request-Id").empty());
        CHECK(json::parse(r->body).at("error").at("code") == "internal_error");
    }
    CHECK(!speak({{"input", "a!"}, {"stream", true}})); // an incomplete body
    {
        const auto r = speak({{"input", "a!"}, {"stream_format", "sse"}});
        CHECK(r && r->status == 200);
        const std::vector<json> got = events(r->body);
        CHECK(got.size() == 2 && got[0].at("type") == "speech.audio.delta");
        CHECK(got[1].at("type") == "error" && got[1].at("error").at("code") == "internal_error");
        CHECK(r->body.find("secret") == std::string::npos);
    }

    // the voice and the sampling fields reach the runner
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"voice", "minh"}, {"seed", 9223372036854775807}, {"temperature", 0.7}, {"top_k", 20}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "minh"}, {"seed", "9223372036854775807"}, {"temperature", "0.7"}, {"top_k", "20"}}));
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"voice", {{"id", "lan"}}}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "lan"}}));
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"voice", "default"}})->status == 200);
    CHECK(params().empty());

    // a voice the model does not have is never another speaker
    CHECK(refused({{"model", "voiced"}, {"input", "a"}, {"voice", "alloy"}}, "voice_not_found", "voice").find("lan, minh") != std::string::npos);
    refused({{"model", "plain"}, {"input", "a"}, {"voice", "lan"}}, "voice_not_found", "voice");
    refused({{"input", "a"}, {"voice", 3}}, "invalid_request", "voice");
    refused({{"input", "a"}, {"voice", {{"name", "lan"}}}}, "invalid_request", "voice");

    // a field that would not be applied is an error; one that asks for nothing is not
    refused({{"model", "plain"}, {"input", "a"}, {"seed", 1}}, "unsupported_parameter", "seed");
    refused({{"model", "voiced"}, {"input", "a"}, {"max_new_tokens", 9}}, "unsupported_parameter", "max_new_tokens");
    refused({{"input", "a"}, {"temprature", 0.5}}, "unsupported_parameter", "temprature");
    refused({{"input", "a"}, {"speed", 1.5}}, "unsupported_parameter", "speed");
    refused({{"input", "a"}, {"instructions", "whisper"}}, "unsupported_parameter", "instructions");
    CHECK(speak({{"input", "a"}, {"speed", 1.0}, {"instructions", ""}, {"seed", nullptr}, {"voice", nullptr}})->status == 200);

    // values out of range
    refused({{"model", "voiced"}, {"input", "a"}, {"seed", -1}}, "invalid_request", "seed");
    refused({{"model", "voiced"}, {"input", "a"}, {"seed", 9223372036854775808ull}}, "invalid_request", "seed");
    refused({{"model", "voiced"}, {"input", "a"}, {"seed", 1.5}}, "invalid_request", "seed");
    refused({{"model", "voiced"}, {"input", "a"}, {"temperature", 2.1}}, "invalid_request", "temperature");
    refused({{"model", "voiced"}, {"input", "a"}, {"temperature", "hot"}}, "invalid_request", "temperature");
    refused({{"model", "voiced"}, {"input", "a"}, {"top_p", 0}}, "invalid_request", "top_p");
    refused({{"model", "voiced"}, {"input", "a"}, {"top_k", 0}}, "invalid_request", "top_k");
    refused({{"input", "a"}, {"response_format", "mp3"}}, "invalid_request", "response_format");
    refused({{"input", "a"}, {"stream_format", "json"}}, "invalid_request", "stream_format");
    refused({{"input", ""}}, "invalid_request", "input");

    // the limit counts characters, not bytes
    std::string text;
    for (int i = 0; i < kMaxSpeechInput; ++i) text += "\xc3\xa0"; // à
    CHECK(CreateSpeechRequest::from_json(json{{"input", text}}.dump()).input == text);
    refused({{"input", text + "a"}}, "input_too_long", "input");

    // the voices, and what /model_info says of each model
    {
        const auto r = cli.Get("/v1/audio/voices?model=voiced");
        CHECK(r && r->status == 200);
        CHECK(json::parse(r->body) == json({{"model", "voiced"}, {"default_voice", "lan"}, {"voices", {"lan", "minh"}},
                                            {"uploaded_voices", json::array()}}));
        const json plain = json::parse(cli.Get("/v1/audio/voices")->body); // the first model
        CHECK(plain.at("model") == "plain" && plain.at("default_voice") == "default" && plain.at("voices").empty());
        const json info = json::parse(cli.Get("/model_info")->body).at("models");
        CHECK(info.at(1).at("speech") == json({{"voices", {"lan", "minh"}}, {"default_voice", "lan"},
                                               {"parameters", {"seed", "temperature", "top_p", "top_k"}}}));
    }

    app.stop();
    server.join();
    for (ServedModel & m : models) {
        m.client.reset();
        m.runner->stop();
    }

    // no model that speaks
    std::vector<ServedModel> none;
    httplib::Server empty;
    create_app(empty, none);
    const int empty_port = empty.bind_to_any_port("127.0.0.1");
    std::thread empty_server([&] { empty.listen_after_bind(); });
    const auto r = httplib::Client("127.0.0.1", empty_port).Get("/v1/audio/voices");
    CHECK(r && r->status == 404 && json::parse(r->body).at("error").at("code") == "model_not_found");
    empty.stop();
    empty_server.join();

    std::printf("test_speech: ok\n");
    return 0;
}
