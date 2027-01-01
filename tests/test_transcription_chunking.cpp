// Long-audio chunking of POST /v1/audio/transcriptions: where the splitter cuts, how the
// texts are joined, the limits, and the whole path through the server with a fake model
// that answers each request with its length in samples.

#include <vwedjat/vwedjat.hpp>

#include "serve/api/openai_api.hpp"
#include "serve/api/protocol.hpp"
#include "serve/audio/audio.hpp"
#include "serve/transcription/transcription_chunking.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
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

constexpr int kRate = 16000;

// a 440 Hz tone of `seconds`, silent over [quiet_from, quiet_to) seconds
static std::vector<float> tone(double seconds, double quiet_from = -1, double quiet_to = -1) {
    std::vector<float> w(size_t(seconds * kRate));
    for (size_t i = 0; i < w.size(); ++i) {
        const double t = double(i) / kRate;
        w[i] = (t >= quiet_from && t < quiet_to) ? 0.0f : float(0.5 * std::sin(2 * 3.14159265358979 * 440 * t));
    }
    return w;
}

static void check_tiles(const std::vector<ChunkSpan> & spans, int64_t n, int64_t max_chunk) {
    CHECK(!spans.empty());
    CHECK(spans.front().start == 0 && spans.back().end == n);
    for (size_t i = 0; i < spans.size(); ++i) {
        CHECK(spans[i].end > spans[i].start && spans[i].end - spans[i].start <= max_chunk);
        if (i > 0) CHECK(spans[i].start == spans[i - 1].end);
    }
}

static void test_split() {
    // within one chunk: one span, and no plan at all
    const std::vector<float> short_audio = tone(10);
    CHECK(split_at_quiet_points(short_audio, kRate, 30 * kRate).size() == 1);
    AudioChunking config;
    config.enabled = true;
    CHECK(plan_audio_chunks(short_audio, kRate, config).empty());

    // the cut falls in the silence within 2 s before each boundary
    const std::vector<float> w = tone(70, 28.5, 28.8);
    const std::vector<ChunkSpan> spans = split_at_quiet_points(w, kRate, 30 * kRate);
    check_tiles(spans, int64_t(w.size()), 30 * kRate);
    CHECK(spans.size() == 3);
    CHECK(spans[0].end >= int64_t(28.5 * kRate) && spans[0].end < int64_t(28.8 * kRate));

    // no quiet point: cut at some window within the search region, never past the boundary
    const std::vector<float> loud = tone(95);
    const std::vector<ChunkSpan> even = split_at_quiet_points(loud, kRate, 30 * kRate);
    check_tiles(even, int64_t(loud.size()), 30 * kRate);
    CHECK(even[0].end >= 28 * kRate);

    // a 0.2 s tail is pulled up to min_tail_s; every chunk still within the limit
    const std::vector<float> tail = tone(30.2);
    const std::vector<ChunkSpan> t = split_at_quiet_points(tail, kRate, 30 * kRate, 0.5);
    check_tiles(t, int64_t(tail.size()), 30 * kRate);
    CHECK(t.back().end - t.back().start >= int64_t(0.5 * kRate));

    // a silent chunk is marked, so it is not decoded: cuts at 28.05 s and 56.1 s, the
    // first silent window of each search region
    const std::vector<float> gap = tone(70, 25, 65);
    const std::vector<ChunkSpan> g = plan_audio_chunks(gap, kRate, config);
    check_tiles(g, int64_t(gap.size()), 30 * kRate);
    CHECK(g.size() == 3 && g[0].has_speech && !g[1].has_speech && g[2].has_speech);
}

static void test_join() {
    CHECK(join_transcript_parts({"hello", " world "}) == "hello world");
    CHECK(join_transcript_parts({"你好", "世界"}) == "你好世界");
    CHECK(join_transcript_parts({"hello", "世界"}) == "hello世界");
    CHECK(join_transcript_parts({"", "  ", "a", "", "b"}) == "a b");
    CHECK(join_transcript_parts({"xin chào", "thế giới"}) == "xin chào thế giới");
    std::string text;
    CHECK(append_transcript_part(text, "one") == "one");
    CHECK(append_transcript_part(text, "") == "");
    CHECK(append_transcript_part(text, "two") == " two");
    CHECK(text == "one two");
}

static void test_limits() {
    AudioChunking c;
    validate_audio_chunking(c);
    CHECK(!needs_chunking(100, c)); // the model did not turn it on
    c.enabled = true;
    CHECK(!needs_chunking(30, c) && needs_chunking(30.1, c));
    check_total_duration(3600, c);
    bool refused = false;
    try {
        check_total_duration(3600.5, c);
    } catch (const ProtocolError &) {
        refused = true;
    }
    CHECK(refused);
    AudioChunking unlimited = c;
    unlimited.max_total_audio_s = 0;
    check_total_duration(1e6, unlimited);

    auto bad = [](const AudioChunking & v) {
        try {
            validate_audio_chunking(v);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    AudioChunking v = c;
    v.max_audio_clip_s = 0;
    CHECK(bad(v));
    v = c;
    v.max_total_audio_s = 10; // shorter than a chunk
    CHECK(bad(v));
    v = c;
    v.max_concurrent_chunks = 0;
    CHECK(bad(v));
    v = c;
    v.min_tail_s = 31; // longer than a chunk
    CHECK(bad(v));
}

//
// through the server
//

std::atomic<int> g_requests{0};

// each request's text: its length in samples
struct LengthRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            ++g_requests;
            StagePayload text;
            text.text = std::to_string(inputs[i].pcm.size());
            out.push_back({batch.items[i].id, text, true});
        }
        return out;
    }
};

struct LengthAsrSimpleScheduler : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "length_asr_simple_scheduler"; }
};

struct LengthAsr : Model {
    AudioChunking chunking;
    // the model refuses requests from this one on; 0: none
    int refuse_from = 0;
    mutable std::atomic<int> n_checked{0};
    void check_request(const OmniRequest &) const override {
        if (++n_checked >= refuse_from && refuse_from > 0) throw BadRequest("file", "too noisy");
    }
    const char * arch() const override { return "length-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return kRate; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {Capability::Transcription}; }
    PipelineConfig pipeline_config() const override {
        PipelineConfig config{{{"asr", SchedulerKind::Simple, SchedulerParams{}, ""}}};
        config.audio_chunking = chunking;
        return config;
    }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<LengthAsrSimpleScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<LengthRunner>();
    }
};

static ServedModel serve_model(const AudioChunking & chunking, int refuse_from = 0) {
    ServedModel m;
    m.name  = "length-asr";
    auto model = std::make_unique<LengthAsr>();
    model->chunking = chunking;
    model->refuse_from = refuse_from;
    m.model  = std::move(model);
    m.runner = std::make_unique<PipelineRunner>(*m.model);
    m.runner->start();
    m.client   = std::make_unique<Client>(*m.runner);
    m.chunking = m.runner->config().audio_chunking;
    validate_audio_chunking(m.chunking);
    return m;
}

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

static httplib::Result post(int port, const std::vector<float> & pcm, bool stream) {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(60);
    httplib::UploadFormDataItems form = {
        {"file", encode_wav(pcm, kRate), "a.wav", "audio/wav"},
        {"model", "length-asr", "", ""},
    };
    if (stream) form.push_back({"stream", "true", "", ""});
    return client.Post("/v1/audio/transcriptions", form);
}

// the lengths in the text, and their sum
static int64_t sum_of(const std::string & text, size_t & count) {
    std::istringstream in(text);
    int64_t sum = 0;
    count = 0;
    for (int64_t n; in >> n;) {
        sum += n;
        ++count;
    }
    return sum;
}

static void test_server() {
    AudioChunking chunking;
    chunking.enabled               = true;
    chunking.max_audio_clip_s      = 5;
    chunking.max_total_audio_s     = 20;
    chunking.max_concurrent_chunks = 2;
    std::vector<ServedModel> models;
    models.push_back(serve_model(chunking));
    with_server(models, [&](int port) {
        // 17 s in chunks of up to 5 s, one silent: the other chunks add up to the rest
        const std::vector<float> audio = tone(17, 5.5, 11.5);
        g_requests = 0;
        httplib::Result r = post(port, audio, false);
        CHECK(r && r->status == 200);
        const std::string text = json::parse(r->body)["text"];
        size_t count = 0;
        const int64_t sum = sum_of(text, count);
        const std::vector<ChunkSpan> spans = plan_audio_chunks(audio, kRate, chunking);
        int64_t speech = 0;
        size_t  n_speech = 0;
        for (const ChunkSpan & s : spans) {
            if (s.has_speech) {
                speech += s.end - s.start;
                ++n_speech;
            }
        }
        CHECK(spans.size() >= 3 && n_speech < spans.size());
        CHECK(count == n_speech && sum == speech && g_requests == int(n_speech));
        std::printf("chunked: %zu chunks, %zu with speech: \"%s\"\n", spans.size(), n_speech, text.c_str());

        // the same as a stream: the deltas add up to the final text
        r = post(port, audio, true);
        CHECK(r && r->status == 200);
        std::string deltas, done;
        std::istringstream events(r->body);
        for (std::string line; std::getline(events, line);) {
            if (line.rfind("data: ", 0) != 0) continue;
            const json e = json::parse(line.substr(6));
            if (e["type"] == "transcript.text.delta") deltas += e["delta"].get<std::string>();
            if (e["type"] == "transcript.text.done") done = e["text"];
        }
        CHECK(deltas == text && done == text);

        // within one chunk: one request of the whole audio
        const std::vector<float> one = tone(1.5);
        r = post(port, one, false);
        CHECK(r && r->status == 200 && json::parse(r->body)["text"] == std::to_string(one.size()));

        // past max_total_audio_s
        r = post(port, tone(20.5), false);
        CHECK(r && r->status == 400);
        std::printf("too long: %s\n", r->body.c_str());
    });

    // The model refuses a chunk, the first or a later one: so is the file, and which part is said,
    // before any is transcribed and also when the server is full.
    for (const int refuse_from : {1, 3}) {
        std::vector<ServedModel> strict;
        strict.push_back(serve_model(chunking, refuse_from));
        strict[0].admission = Admission::create(1, 0);
        const std::shared_ptr<void> running = strict[0].admission->enter();
        g_requests = 0;
        with_server(strict, [&](int port) {
            const httplib::Result r = post(port, tone(17), false);
            CHECK(r && r->status == 400);
            const json error = json::parse(r->body)["error"];
            CHECK(error["param"] == "file" && error["code"] == "invalid_request");
            const std::string message = error["message"];
            CHECK(message.rfind("chunk " + std::to_string(refuse_from - 1) + " (", 0) == 0 && message.find("too noisy") != std::string::npos);
            CHECK(g_requests == 0);
            CHECK(post(port, tone(1.5), false)->status == 400); // nor a short file
        });
        strict[0].client.reset();
        strict[0].runner->stop();
    }

    // a model that did not opt in takes long audio whole
    std::vector<ServedModel> whole;
    AudioChunking off = chunking;
    off.enabled = false;
    whole.push_back(serve_model(off));
    with_server(whole, [](int port) {
        const std::vector<float> audio = tone(25);
        httplib::Result r = post(port, audio, false);
        CHECK(r && r->status == 200 && json::parse(r->body)["text"] == std::to_string(audio.size()));
    });
    for (auto & m : models) m.runner->stop();
    for (auto & m : whole) m.runner->stop();
}

int main() {
    test_split();
    test_join();
    test_limits();
    test_server();
    std::printf("test_transcription_chunking: ok\n");
    return 0;
}
