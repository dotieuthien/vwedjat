// --max-running-requests / --max-queued-requests: a request runs, waits for a place in
// arrival order, or is refused at once (HTTP 503) when the queue is full.

#include <vwedjat/vwedjat.hpp>

#include "serve/admission.hpp"
#include "serve/audio.hpp"
#include "serve/openai_api.hpp"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::serve;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

template <class Cond>
static void wait_until(Cond cond) {
    for (int i = 0; i < 5000 && !cond(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(cond());
}

static void test_admission() {
    bool refused = false;
    try {
        Admission::create(0, 0);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    CHECK(refused);

    auto a = Admission::create(2, 2);
    std::shared_ptr<void> p1 = a->enter(), p2 = a->enter();
    CHECK(p1 && p2 && a->running() == 2 && a->queued() == 0);

    // two more wait, in the order they came; a fifth is refused at once
    std::vector<int> order;
    std::mutex order_mu;
    std::shared_ptr<void> got[2];
    auto waiter = [&](int k) {
        got[k] = a->enter();
        std::lock_guard<std::mutex> lock(order_mu);
        order.push_back(k);
    };
    std::thread w0(waiter, 0);
    wait_until([&] { return a->queued() == 1; });
    std::thread w1(waiter, 1);
    wait_until([&] { return a->queued() == 2; });
    CHECK(!a->enter());

    p1.reset(); // a place frees: the first waiter takes it
    wait_until([&] { return a->queued() == 1; });
    {
        std::lock_guard<std::mutex> lock(order_mu);
        CHECK(order.size() == 1 && order[0] == 0);
    }
    p2.reset();
    w0.join();
    w1.join();
    CHECK(order.size() == 2 && order[1] == 1 && got[0] && got[1] && a->running() == 2 && a->queued() == 0);
    got[0].reset();
    got[1].reset();
    CHECK(a->running() == 0);

    // S2S: as many conversations as the stages have slots, none queued
    PipelineConfig config;
    SchedulerParams few, many;
    few.max_slots  = 2;
    many.max_slots = 8;
    config.stages = {{"a", SchedulerKind::Session, many, "b"}, {"b", SchedulerKind::Session, few, ""}};
    auto s2s = Admission::for_model(config, Task::S2S, 256, 256);
    CHECK(s2s->max_running() == 2 && s2s->max_queued() == 0);
    CHECK(Admission::for_model(config, Task::S2S, 1, 256)->max_running() == 1);
    auto asr = Admission::for_model(config, Task::ASR, 256, 128);
    CHECK(asr->max_running() == 256 && asr->max_queued() == 128);
    refused = false;
    try {
        Admission::for_model(config, Task::S2S, 0, 0);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    CHECK(refused);

    // a place outlives the admission object's last other owner
    std::shared_ptr<void> kept = Admission::create(1, 0)->enter();
    CHECK(kept);
    kept.reset();
}

//
// through the server: one request runs, the next is refused while it does
//

std::mutex              g_gate_mu;
std::condition_variable g_gate_cv;
bool                    g_gate_open = false;
std::atomic<int>        g_in_runner{0};

struct GatedRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> &) override {
        ++g_in_runner;
        std::unique_lock<std::mutex> lock(g_gate_mu);
        g_gate_cv.wait(lock, [] { return g_gate_open; });
        std::vector<ModelRunnerOutput> out;
        for (const auto & item : batch.items) {
            StagePayload text;
            text.text = "ok";
            out.push_back({item.id, text, true});
        }
        return out;
    }
};

struct GatedAsrSimpleScheduler : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "gated_asr_simple_scheduler"; }
};

struct GatedAsr : Model {
    const char * arch() const override { return "gated-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return 16000; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {Capability::Transcription}; }
    PipelineConfig pipeline_config() const override { return {{{"asr", SchedulerKind::Simple, SchedulerParams{}, ""}}}; }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<GatedAsrSimpleScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<GatedRunner>();
    }
};

static void test_server() {
    std::vector<ServedModel> models(1);
    ServedModel & m = models[0];
    m.name   = "gated-asr";
    m.model  = std::make_unique<GatedAsr>();
    m.runner = std::make_unique<PipelineRunner>(*m.model);
    m.runner->start();
    m.client    = std::make_unique<Client>(*m.runner);
    m.admission = Admission::create(1, 0);

    httplib::Server app;
    create_app(app, models);
    const int port = app.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread server([&] { app.listen_after_bind(); });

    auto post = [port] {
        httplib::Client cli("127.0.0.1", port);
        cli.set_read_timeout(30);
        const httplib::UploadFormDataItems form = {
            {"file", encode_wav(std::vector<float>(1600, 0.1f), 16000), "a.wav", "audio/wav"},
        };
        return cli.Post("/v1/audio/transcriptions", form);
    };
    httplib::Result first;
    std::thread running([&] { first = post(); });
    wait_until([] { return g_in_runner.load() == 1; });

    const httplib::Result busy = post();
    CHECK(busy && busy->status == 503 && busy->body.find("busy") != std::string::npos);
    CHECK(busy->get_header_value("Retry-After") == "1");
    CHECK(busy->body.find("\"code\":\"server_busy\"") != std::string::npos);
    std::printf("refused: %s\n", busy->body.c_str());

    {
        std::lock_guard<std::mutex> lock(g_gate_mu);
        g_gate_open = true;
    }
    g_gate_cv.notify_all();
    running.join();
    CHECK(first && first->status == 200 && first->body.find("ok") != std::string::npos);
    wait_until([&] { return m.admission->running() == 0; });
    const httplib::Result after = post(); // the place is free again
    CHECK(after && after->status == 200);

    app.stop();
    server.join();
    m.runner->stop();
}

int main() {
    test_admission();
    test_server();
    std::printf("test_admission: ok\n");
    return 0;
}
