// Metrics registry, Prometheus text format, Spans and the trace file; then the
// series a pipeline records for one request.

#include <vwedjat/vwedjat.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace vwedjat;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static bool contains(const std::string & s, const std::string & part) {
    return s.find(part) != std::string::npos;
}

static const metrics::Sample * find(const std::vector<metrics::Sample> & all, const std::string & name,
                                    const std::string & key, const std::string & value) {
    for (const auto & s : all) {
        if (s.name != name) continue;
        for (const auto & [k, v] : s.labels) if (k == key && v == value) return &s;
    }
    return nullptr;
}

static void test_registry() {
    auto & c = metrics::counter("vwedjat_test_total", "A counter", {{"model", "m"}});
    c.inc();
    c.inc(2.5);
    CHECK(c.value() == 3.5);
    CHECK(&metrics::counter("vwedjat_test_total", "A counter", {{"model", "m"}}) == &c); // same series
    CHECK(&metrics::counter("vwedjat_test_total", "A counter", {{"model", "n"}}) != &c);

    auto & g = metrics::gauge("vwedjat_test_gauge", "A gauge");
    g.set(4);
    g.dec();
    CHECK(g.value() == 3);

    bool threw = false;
    try {
        metrics::gauge("vwedjat_test_total", "A counter");
    } catch (const std::logic_error &) {
        threw = true;
    }
    CHECK(threw); // a name keeps its type

    auto & h = metrics::histogram("vwedjat_test_seconds", "A histogram", {{"q", "a\"b"}}, {0.1, 1.0});
    h.observe(0.05);
    h.observe(0.1);  // le is inclusive
    h.observe(0.5);
    h.observe(5.0);  // +Inf
    CHECK(h.count() == 4);
    CHECK(std::fabs(h.sum() - 5.65) < 1e-9);
    const auto counts = h.counts();
    CHECK(counts.size() == 3 && counts[0] == 2 && counts[1] == 1 && counts[2] == 1);
    CHECK(h.quantile(0.5) == 0.1);       // the 2nd of 4 is the top of the first bucket
    CHECK(h.quantile(1.0) == 1.0);       // +Inf reports the last bound

    const std::string text = metrics::render();
    CHECK(contains(text, "# TYPE vwedjat_test_total counter\n"));
    CHECK(contains(text, "vwedjat_test_total{model=\"m\"} 3.5\n"));
    CHECK(contains(text, "# TYPE vwedjat_test_seconds histogram\n"));
    CHECK(contains(text, "vwedjat_test_seconds_bucket{q=\"a\\\"b\",le=\"0.1\"} 2\n"));
    CHECK(contains(text, "vwedjat_test_seconds_bucket{q=\"a\\\"b\",le=\"+Inf\"} 4\n")); // cumulative
    CHECK(contains(text, "vwedjat_test_seconds_count{q=\"a\\\"b\"} 4\n"));
    CHECK(text.find("# HELP vwedjat_test_total") == text.rfind("# HELP vwedjat_test_total")); // once per name
}

static void test_span_and_trace(const std::string & dir) {
    const std::string path = dir + "/test_metrics.trace.json";
    trace::start(path);
    metrics::set_thread_labels("fake", "stage0");
    trace::set_thread_name("fake/stage0");
    { metrics::Span span("step"); }
    trace::stop();

    const auto all = metrics::snapshot();
    const metrics::Sample * s = find(all, "vwedjat_model_span_seconds", "span", "step");
    CHECK(s && s->is_histogram);
    uint64_t n = 0;
    for (uint64_t k : s->counts) n += k;
    CHECK(n == 1);

    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string json = ss.str();
    CHECK(json.rfind("[\n", 0) == 0);
    CHECK(contains(json, "\"name\":\"step\",\"cat\":\"model\",\"ph\":\"X\""));
    CHECK(contains(json, "\"name\":\"thread_name\""));
    CHECK(json.size() >= 4 && json.substr(json.size() - 4) == "{}]\n");
    std::remove(path.c_str());
}

//
// a one-stage model whose runner echoes the length of its input
//

struct EchoRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            metrics::Span span("echo");
            StagePayload p;
            p.text = std::to_string(inputs[i].pcm.size());
            out.push_back({batch.items[i].id, p, false});
        }
        return out;
    }
};

struct EchoSimpleScheduler : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "metrics_echo_simple_scheduler"; }
};

struct EchoModel : Model {
    const char * arch() const override { return "metrics-echo"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return 1000; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {Capability::Transcription}; }
    PipelineConfig pipeline_config() const override { return {{{"echo", SchedulerKind::Simple, {}, ""}}}; }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<EchoSimpleScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<EchoRunner>();
    }
};

static void test_pipeline_series() {
    EchoModel model;
    PipelineRunner runner(model);
    runner.start();
    Client client(runner);

    OmniRequest request;
    request.inputs.pcm.assign(500, 0.0f); // 0.5 s at 1000 Hz
    const std::string id = client.submit(request);
    std::string text;
    for (;;) {
        const StreamItem item = client.recv(id);
        CHECK(item.error.empty());
        text += item.data.text;
        if (item.done) break;
    }
    CHECK(text == "500");

    const auto all = metrics::snapshot();
    auto value = [&](const char * name) {
        const metrics::Sample * s = find(all, name, "model", "metrics-echo");
        CHECK(s);
        if (!s->is_histogram) return s->value;
        uint64_t n = 0;
        for (uint64_t k : s->counts) n += k;
        return double(n);
    };
    CHECK(value("vwedjat_num_requests_total") == 1);
    CHECK(value("vwedjat_num_active_requests") == 0);
    CHECK(value("vwedjat_audio_input_seconds_total") == 0.5);
    CHECK(value("vwedjat_text_output_bytes_total") == 3);
    CHECK(value("vwedjat_e2e_request_latency_seconds") == 1);    // observations
    CHECK(value("vwedjat_time_to_first_output_seconds") == 1);
    CHECK(value("vwedjat_final_latency_seconds") == 1);
    CHECK(value("vwedjat_stage_batch_latency_seconds") >= 1);
    CHECK(value("vwedjat_stage_max_slots") == SchedulerParams{}.max_slots);
    const metrics::Sample * span = find(all, "vwedjat_model_span_seconds", "span", "echo");
    CHECK(span && find(all, "vwedjat_model_span_seconds", "stage", "echo")); // labelled by the stage thread
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    test_registry();
    test_span_and_trace(dir);
    test_pipeline_series();
    std::printf("test_metrics: ok\n");
    return 0;
}
