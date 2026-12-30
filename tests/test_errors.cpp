// The server's errors: OpenAI's error object ({"error": {"message", "type", "param",
// "code"}}) with the status and code of each case, and the model's own message kept out of
// a 500.

#include <vwedjat/vwedjat.hpp>

#include "serve/audio.hpp"
#include "serve/openai_api.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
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

// 1600 samples transcribe, 3200 are not implemented yet, 4800 fail
struct PickyRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            if (inputs[i].pcm.size() == 3200) throw NotImplemented("picky: long audio not implemented");
            if (inputs[i].pcm.size() == 4800) throw std::runtime_error("picky: cannot open /secret/kernel.bin");
            StagePayload text;
            text.text = "ok";
            out.push_back({batch.items[i].id, text, true});
        }
        return out;
    }
};

struct PickyAsrSimpleScheduler : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "picky_asr_simple_scheduler"; }
};

struct PickyAsr : Model {
    const char *      arch() const override { return "picky-asr"; }
    Task              task() const override { return Task::ASR; }
    uint32_t          sample_rate() const override { return 16000; }
    std::string       describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {true, false, false}; }
    std::string check_param(const std::string & name, const std::string & value) const override { // any language but "xx"
        return name == "language" && value == "xx" ? "picky has no language 'xx'" : "";
    }
    PipelineConfig    pipeline_config() const override { return {{{"asr", SchedulerKind::Simple, SchedulerParams{}, ""}}}; }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<PickyAsrSimpleScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<PickyRunner>();
    }
};

// the status and the error object of a response
struct Answer {
    int  status = 0;
    json error;
};

static Answer answer(const httplib::Result & r) {
    CHECK(r);
    Answer a;
    a.status = r->status;
    if (r->status >= 400) {
        CHECK(r->get_header_value("Content-Type") == "application/json");
        const json body = json::parse(r->body);
        a.error = body.at("error");
        // every error has the four fields of OpenAI's error object
        CHECK(a.error.at("message").is_string() && a.error.contains("param") && a.error.at("code").is_string());
        CHECK(a.error.at("type") == (r->status < 500 ? "invalid_request_error" : "server_error"));
    }
    return a;
}

static void check(const Answer & a, int status, const char * code, const char * param = nullptr) {
    if (a.status != status || a.error.value("code", "") != code) {
        std::fprintf(stderr, "expected %d %s, got %d %s\n", status, code, a.status, a.error.dump().c_str());
    }
    CHECK(a.status == status && a.error.at("code") == code);
    CHECK(param ? a.error.at("param") == param : a.error.at("param").is_null());
}

int main() {
    std::vector<ServedModel> models(1);
    ServedModel & m = models[0];
    m.name   = "picky";
    m.model  = std::make_unique<PickyAsr>();
    TaskEngineArgs engine; // --asr.engine.max_batch_size 3: shown by /model_info
    engine.asr.max_batch_size = 3;
    m.runner = std::make_unique<PipelineRunner>(*m.model, engine);
    m.runner->start();
    m.client = std::make_unique<Client>(*m.runner);

    httplib::Server app;
    create_app(app, models);
    const int port = app.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread server([&] { app.listen_after_bind(); });
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30);

    auto transcribe = [&](size_t samples, int rate = 16000, const char * stream = "false", const char * bytes = nullptr,
                          const char * language = nullptr) {
        httplib::UploadFormDataItems form = {{"stream", stream, "", ""}};
        if (language) form.push_back({"language", language, "", ""});
        form.push_back({"file", bytes ? std::string(bytes) : encode_wav(std::vector<float>(samples, 0.1f), rate), "a.wav", "audio/wav"});
        return answer(cli.Post("/v1/audio/transcriptions", form));
    };

    CHECK(transcribe(1600).status == 200);
    {
        const auto r = cli.Get("/model_info");
        CHECK(r && r->status == 200);
        const json stage = json::parse(r->body).at("models").at(0).at("stages").at(0);
        CHECK(stage.at("max_batch_size") == 3);
        CHECK(stage.at("max_slots") == m.runner->config().stages[0].params.max_slots);
        CHECK(stage.at("max_batch_units") == m.runner->config().stages[0].params.max_batch_units);
    }
    // request errors: 400 with the field at fault
    check(answer(cli.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"model", "picky", "", ""}})),
          400, "invalid_request", "file");
    check(transcribe(1600, 16000, "maybe"), 400, "invalid_request", "stream");
    CHECK(transcribe(1600, 16000, "True").status == 200);
    check(transcribe(0, 16000, "false", "not a wav"), 400, "invalid_audio", "file");
    check(transcribe(1600, 8000), 400, "invalid_audio", "file");
    // a value the model does not take, with the model's reason; the pipeline refuses it too
    const Answer language = transcribe(1600, 16000, "false", nullptr, "xx");
    check(language, 400, "invalid_value", "language");
    CHECK(language.error.at("message") == "picky has no language 'xx'");
    CHECK(transcribe(1600, 16000, "false", nullptr, "en").status == 200);
    {
        OmniRequest request;
        request.inputs.pcm.assign(1600, 0.1f);
        request.params["language"] = "xx";
        std::string refused;
        try {
            m.client->submit(request);
        } catch (const std::runtime_error & e) {
            refused = e.what();
        }
        CHECK(refused == "picky-asr: parameter 'language': picky has no language 'xx'");
        request.params["language"] = "en";
        const std::string id = m.client->submit(request);
        std::string text;
        for (;;) {
            const StreamItem item = m.client->recv(id);
            CHECK(item.error.empty());
            text += item.data.text;
            if (item.done) break;
        }
        CHECK(text == "ok");
    }
    check(answer(cli.Post("/v1/audio/speech", R"({"input": "hi"})", "application/json")), 404, "model_not_found", "model");
    check(answer(cli.Post("/v1/audio/speech", "{", "application/json")), 400, "invalid_request");
    // no such route: a JSON body too
    check(answer(cli.Get("/v1/nothing")), 404, "not_found");
    // the model's failures: 501 while its code is not written, 500 otherwise, without its message
    const Answer todo = transcribe(3200);
    check(todo, 501, "not_implemented");
    CHECK(todo.error.at("message").get<std::string>().find("not implemented") != std::string::npos);
    const Answer failed = transcribe(4800);
    check(failed, 500, "internal_error");
    CHECK(failed.error.at("message").get<std::string>().find("secret") == std::string::npos);
    // the same failure as a server-sent event: the first item fails before the response starts
    check(transcribe(4800, 16000, "true"), 500, "internal_error");

    app.stop();
    server.join();
    m.client.reset();
    m.runner->stop();
    std::printf("test_errors: ok\n");
    return 0;
}
