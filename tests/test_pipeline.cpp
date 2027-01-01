// Runs real pipelines (one thread per stage) with fake model runners, through the Client:
// a CosyVoice3-shaped TTS pipeline and a streaming ASR one.

#include <vwedjat/schedulers.hpp>
#include <vwedjat/client.hpp>
#include <vwedjat/metrics.hpp>
#include <vwedjat/pipeline.hpp>

#include "scheduling/chunked_session.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

using namespace vwedjat;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

//
// TTS: preprocessing [simple] -> tts_engine [omni] -> vocoder [streaming_vocoder]
//

// 2 text bytes -> 1 text token
struct FakePreprocessing : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            CHECK(batch.items[i].params); // a stage gives every item its request's, if only an empty map
            StagePayload tokens;
            tokens.tokens.assign(inputs[i].text.size() / 2, 7);
            out.push_back({batch.items[i].id, tokens, false});
        }
        return out;
    }
};

// prefill emits nothing; each decode step emits 1 speech token; stops after 5, or after
// as many as the request's "steps". Refuses the request at the step "refuse_at". One with
// "until_refusal" goes on, silent, until another was refused: the two share that batch.
std::atomic<size_t> g_refused_among{0}; // requests in the batch of the last refusal

struct FakeTtsEngine : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            CHECK(item.params);
            // "refuse_at" 0: the prefill
            if (item.has("refuse_at") && item.integer("refuse_at", 0) == (item.phase == Phase::Prefill ? 0 : item.pos + 1)) {
                g_refused_among = batch.items.size();
                out.push_back({item.id});
                out.back().error = BadRequest("input", "'input' is too long");
                continue;
            }
            if (item.phase == Phase::Prefill) {
                CHECK(int64_t(inputs[i].tokens.size()) == item.n_units);
                out.push_back({item.id, {}, false});
            } else {
                const int64_t steps = item.integer("steps", 5);
                StagePayload speech;
                if (item.pos < steps) speech.tokens = {int32_t(item.pos)};
                out.push_back({item.id, speech, item.pos + 1 >= steps && (g_refused_among > 0 || !item.boolean("until_refusal", false))});
            }
        }
        return out;
    }
};

// 1 speech token -> 10 samples, louder for the request's "voice" "loud"; throws on a token
// when `fail`
struct FakeVocoder : ModelRunner {
    bool fail = false;
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (fail) throw NotImplemented("not implemented");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            CHECK(batch.items[i].params);
            StagePayload audio;
            audio.pcm.assign(inputs[i].tokens.size() * 10, batch.items[i].text(SpeechParameter::Voice) == "loud" ? 1.0f : 0.5f);
            out.push_back({batch.items[i].id, audio, false});
        }
        return out;
    }
};

struct FakeTtsPreprocessingSimpleScheduler : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "fake_tts_preprocessing_simple_scheduler"; }
};
struct FakeTtsTtsEngineOmniScheduler : OmniScheduler {
    using OmniScheduler::OmniScheduler;
    const char * name() const override { return "fake_tts_tts_engine_omni_scheduler"; }
};
struct FakeTtsVocoderStreamingVocoderScheduler : StreamingVocoderScheduler {
    using StreamingVocoderScheduler::StreamingVocoderScheduler;
    const char * name() const override { return "fake_tts_vocoder_streaming_vocoder_scheduler"; }
};

struct FakeTts : Model {
    bool vocoder_fails = false;
    int  slots         = 0; // of tts_engine and vocoder; 0: the default

    const char * arch() const override { return "fake-tts"; }
    Task         task() const override { return Task::TTS; }
    uint32_t     sample_rate() const override { return 24000; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {Capability::Speech}; }
    void check_request(const OmniRequest & request) const override {
        if (request.integer("steps", 5) < 1) throw BadRequest("steps", "'steps' must be from 1");
    }
    PipelineConfig pipeline_config() const override {
        SchedulerParams tts, voc;
        voc.first_chunk = 2;
        voc.chunk       = 4;
        if (slots > 0) tts.max_slots = voc.max_slots = slots;
        return {{
            {"preprocessing", SchedulerKind::Simple,           {},  "tts_engine"},
            {"tts_engine",    SchedulerKind::Omni,             tts, "vocoder"},
            {"vocoder",       SchedulerKind::StreamingVocoder, voc, ""},
        }};
    }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<FakeTtsPreprocessingSimpleScheduler>(stage.params);
        if (stage.name == "tts_engine") return std::make_unique<FakeTtsTtsEngineOmniScheduler>(stage.params);
        return std::make_unique<FakeTtsVocoderStreamingVocoderScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<FakePreprocessing>();
        if (stage.name == "tts_engine")    return std::make_unique<FakeTtsEngine>();
        auto vocoder  = std::make_unique<FakeVocoder>();
        vocoder->fail = vocoder_fails;
        return vocoder;
    }
};

//
// ASR: asr [session], one letter per chunk of 4 samples
//

std::atomic<size_t> g_max_asr_batch{0}; // largest batch the fake ASR runner saw

struct FakeAsrRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        g_max_asr_batch = std::max(g_max_asr_batch.load(), batch.items.size());
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            if (batch.items[i].phase == Phase::Decode) { // end of stream: nothing left to flush
                CHECK(inputs[i].pcm.empty());
                out.push_back({batch.items[i].id, {}, true});
                continue;
            }
            CHECK(!inputs[i].pcm.empty());
            StagePayload text;
            text.text = std::string(1, char((batch.items[i].boolean("upper", false) ? 'A' : 'a') + batch.items[i].pos / 4));
            out.push_back({batch.items[i].id, text, false});
        }
        return out;
    }
};

// a streaming ASR model's scheduler: one chunk a step, then a flush
struct FakeAsrSessionScheduler : SessionScheduler {
    using SessionScheduler::SessionScheduler;
    const char * name() const override { return "fake_asr_session_scheduler"; }
    bool    decodes() const override { return true; }
    bool    is_ready(const Request & r) const override { return chunked_session::is_ready(r, params().chunk); }
    int64_t step_units(const Request & r) const override { return chunked_session::step_units(r, params().chunk); }
    bool    fits(const ScheduleBatch & batch, const Request & r, int64_t n) const override {
        return chunked_session::same_length(batch, r, n) && SessionScheduler::fits(batch, r, n);
    }
};

struct FakeAsr : Model {
    const char * arch() const override { return "fake-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return 16000; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {Capability::Transcription, Capability::RealtimeTranscription}; }
    PipelineConfig pipeline_config() const override {
        SchedulerParams p;
        p.chunk = 4;
        return {{{"asr", SchedulerKind::Session, p, ""}}};
    }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<FakeAsrSessionScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<FakeAsrRunner>();
    }
};

// An ASR model that says how much of a request's audio is done (ModelRunnerOutput::audio_done):
// nothing, what it consumed, or far more than it was given; text or none; a sample above
// 0.9 makes it fail.
std::atomic<int>  g_claim{0}; // 0 nothing, 1 the samples consumed, 2 too much
std::atomic<bool> g_text{true};

struct ProgressAsrRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            if (item.phase == Phase::Decode) {
                out.push_back({item.id, {}, true});
                continue;
            }
            for (float x : inputs[i].pcm) {
                if (x > 0.9f) throw std::runtime_error("progress-asr: a sample out of range");
            }
            StagePayload text;
            if (g_text) text.text = "a";
            const int64_t done = g_claim == 1 ? item.pos + int64_t(inputs[i].pcm.size()) : g_claim == 2 ? int64_t(1) << 40 : 0;
            out.push_back({item.id, text, false, done});
        }
        return out;
    }
};

struct ProgressAsr : FakeAsr {
    const char * arch() const override { return "progress-asr"; }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<ProgressAsrRunner>();
    }
};

// seconds in a vwedjat_audio_* series of progress-asr (16 kHz), as samples
static double audio_samples(const char * name) {
    for (const auto & s : metrics::snapshot()) {
        if (s.name != name) continue;
        for (const auto & [k, v] : s.labels) if (k == "model" && v == "progress-asr") return s.value * 16000.0;
    }
    std::fprintf(stderr, "no series %s\n", name);
    std::exit(1);
}

static bool near(double a, double b) { return a > b - 1e-6 && a < b + 1e-6; }

// A model whose scheduler changes more hooks: streams run in pairs, and a stream alone
// waits up to 200 ms for a partner.
struct PairedAsrSessionScheduler : FakeAsrSessionScheduler {
    using FakeAsrSessionScheduler::FakeAsrSessionScheduler;
    const char * name() const override { return "paired_asr_session_scheduler"; }
    bool fits(const ScheduleBatch & batch, const Request & r, int64_t n) const override {
        return batch.items.size() < 2 && FakeAsrSessionScheduler::fits(batch, r, n);
    }
    Clock::duration hold(const std::vector<const Request *> & ready, Clock::time_point now) const override {
        Clock::time_point oldest = ready[0]->ready_since;
        for (const Request * r : ready) oldest = std::min(oldest, r->ready_since);
        const Clock::time_point deadline = oldest + std::chrono::milliseconds(200);
        return ready.size() < 2 && now < deadline ? deadline - now : Clock::duration::zero();
    }
};

struct PairedAsr : FakeAsr {
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<PairedAsrSessionScheduler>(stage.params);
    }
};

// Refused: a model without a scheduler of its own, one whose scheduler is not of its
// stage's kind, and one whose scheduler's name does not say the stage and the kind.
struct NoSchedulerAsr : FakeAsr {
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig &) const override { return nullptr; }
};
struct MismatchedAsrSimpleScheduler : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "mismatched_asr_simple_scheduler"; }
};
struct MismatchedAsr : FakeAsr {
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<MismatchedAsrSimpleScheduler>(stage.params);
    }
};
struct MisnamedScheduler : SessionScheduler {
    using SessionScheduler::SessionScheduler;
    const char * name() const override { return "pair_scheduler"; }
};
struct MisnamedAsr : FakeAsr {
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<MisnamedScheduler>(stage.params);
    }
};

// built from default params, not the stage's (max_slots 64, chunk 1 instead of 4)
struct DefaultParamsAsr : FakeAsr {
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig &) const override {
        return std::make_unique<FakeAsrSessionScheduler>(SchedulerParams{});
    }
};

// what stage_scheduler throws for `model`; empty when it does not
static std::string refusal(const Model & model) {
    try {
        stage_scheduler(model, model.pipeline_config().stages[0]);
    } catch (const std::logic_error & e) {
        return e.what();
    }
    return "";
}

// whole output of a request; throws when it fails
static StagePayload collect(Client & client, const std::string & id) {
    StagePayload out;
    for (;;) {
        StreamItem item = client.recv(id);
        if (!item.error.empty()) throw std::runtime_error(item.error);
        out.append(item.data);
        if (item.done) return out;
    }
}

static std::vector<float> speech(Client & client, const std::string & text) {
    OmniRequest request;
    request.inputs.text = text;
    return collect(client, client.submit(request)).pcm;
}

static std::string transcription(Client & client, const std::vector<float> & pcm) {
    OmniRequest request;
    request.inputs.pcm = pcm;
    return collect(client, client.submit(request)).text;
}

// the message of the std::invalid_argument `f` throws; empty when it does not
template <class F> static std::string invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument & e) {
        return e.what();
    }
    return "";
}

static bool has(const std::string & s, const char * part) { return s.find(part) != std::string::npos; }

static StagePayload pcm(size_t n) {
    StagePayload p;
    p.pcm.assign(n, 0.1f);
    return p;
}

template <typename F>
static std::string logic_error(F && f) {
    try {
        f();
    } catch (const std::logic_error & e) {
        return e.what();
    }
    return "";
}

// what a runner reads of a request
static void test_typed_parameters() {
    const RequestParams params{{"voice", "lan"}, {"seed", 9223372036854775807}, {"temperature", 1e-5}, {"top_k", 20}, {"speed", 1.5},
                               {"num_steps", 32}, {"trim", true}}; // and two of the model's own
    BatchItem item{};
    CHECK(item.integer(SpeechParameter::Seed, 7) == 7 && item.text(SpeechParameter::Voice).empty()); // no request
    item.params = &params;
    CHECK(item.text(SpeechParameter::Voice) == "lan" && item.text(SpeechParameter::Language, "vi") == "vi");
    CHECK(item.integer(SpeechParameter::Seed, 0) == 9223372036854775807);
    CHECK(item.number(SpeechParameter::Temperature, 1.0) == 1e-5 && item.number(SpeechParameter::TopP, 0.9) == 0.9);
    CHECK(item.number(SpeechParameter::TopK, 0) == 20.0);
    CHECK(logic_error([&] { item.integer(SpeechParameter::Speed, 1); }).find("speed is '1.5'") != std::string::npos);
    CHECK(!logic_error([&] { item.number(SpeechParameter::Voice, 1); }).empty());
    CHECK(item.integer("num_steps", 10) == 32 && item.boolean("trim", false) && item.boolean("denoise", true) && item.number("cfg_scale", 3.5) == 3.5);
    CHECK(item.has("trim") && !item.has("denoise") && item.has(SpeechParameter::TopK) && !item.has(SpeechParameter::TopP));
    CHECK(logic_error([&] { item.text("trim"); }).find("trim is 'true', read as string") != std::string::npos);
    CHECK(!logic_error([&] { item.integer("trim", 1); }).empty() && !logic_error([&] { item.boolean("num_steps", true); }).empty());

    OmniRequest request; // what Model::check_request reads: the same
    CHECK(request.integer(SpeechParameter::TopK, 5) == 5);
    request.params = params;
    CHECK(request.text(SpeechParameter::Voice) == "lan" && request.integer(SpeechParameter::TopK, 5) == 20);
    CHECK(request.number(SpeechParameter::Speed, 1) == 1.5);
    CHECK(!logic_error([&] { request.integer(SpeechParameter::Speed, 1); }).empty());
    CHECK(request.integer("num_steps", 10) == 32 && request.boolean("trim", false));
}

int main() {
    test_typed_parameters();

    // features (a model's frames between two of its stages) count as units and move like the rest
    {
        StagePayload a;
        a.features = {1, 2, 3};
        StagePayload b;
        b.features = {4, 5};
        a.append(b);
        CHECK(a.n_units() == 5 && !a.empty());
        const StagePayload head = a.take_front(4);
        CHECK((head.features == std::vector<float>{1, 2, 3, 4}));
        CHECK((a.features == std::vector<float>{5}));
    }
    // whole payloads pass between the stages without a copy
    {
        StagePayload a = pcm(16000), inbox;
        const float * samples = a.pcm.data();
        inbox.append(std::move(a));
        CHECK(inbox.pcm.data() == samples);
        const StagePayload whole = inbox.take_front(16000);
        CHECK(whole.pcm.data() == samples && whole.pcm.size() == 16000 && inbox.empty());
        StagePayload more = pcm(2);
        more.append(pcm(3));
        CHECK(more.pcm.size() == 5);
    }

    // TTS, streamed out: text -> tokens -> speech tokens -> PCM
    {
        FakeTts model;
        PipelineRunner runner(model);
        runner.start();
        Client client(runner);

        OmniRequest request;
        request.inputs.text = "xin chao"; // 8 bytes -> 4 tokens
        const std::string id = client.submit(request);

        size_t n_samples = 0;
        int    n_chunks  = 0;
        for (;;) {
            const StreamItem item = client.recv(id);
            CHECK(item.error.empty());
            n_samples += item.data.pcm.size();
            n_chunks  += item.data.pcm.empty() ? 0 : 1;
            if (item.done) break;
        }
        CHECK(n_samples == 50); // 5 speech tokens -> 50 samples
        CHECK(n_chunks >= 2);   // the first chunk (2 tokens) came out before the rest
        CHECK(!client.get_status(id).has_value()); // forgotten after its last item

        CHECK(speech(client, "abcd").size() == 50);
    }

    // Request parameters reach the runners of every stage, each request with its own:
    // "steps" is read in tts_engine and "voice" in vocoder. With one slot in those two
    // stages the requests wait for it there, and their parameters with them.
    for (int slots : {0, 1}) {
        FakeTts model;
        model.slots = slots;
        PipelineRunner runner(model);
        runner.start();
        Client client(runner);

        struct Case { int steps; const char * voice; size_t samples; float value; };
        const Case cases[] = {{3, "loud", 30, 1.0f}, {0, nullptr, 50, 0.5f}, {7, nullptr, 70, 0.5f}, {0, "loud", 50, 1.0f}};
        std::vector<std::string> ids;
        for (const Case & c : cases) {
            OmniRequest request;
            request.inputs.text = "abcd";
            if (c.steps) request.params["steps"] = c.steps;
            if (c.voice) request.params["voice"] = c.voice;
            ids.push_back(client.submit(request));
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const std::vector<float> pcm = collect(client, ids[i]).pcm;
            CHECK(pcm.size() == cases[i].samples);
            CHECK(std::all_of(pcm.begin(), pcm.end(), [&](float x) { return x == cases[i].value; }));
        }
    }

    // a failing stage fails the request with its error; the pipeline keeps serving
    {
        FakeTts model;
        model.vocoder_fails = true;
        PipelineRunner runner(model);
        runner.start();
        Client client(runner);

        bool threw = false;
        try {
            speech(client, "abcd");
        } catch (const std::runtime_error & e) {
            threw = std::string(e.what()) == "vocoder: not implemented";
        }
        CHECK(threw);
        threw = false;
        try { speech(client, "efgh"); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);
        // the kind of failure travels with it, for the server's status code
        OmniRequest request;
        request.inputs.text = "ijkl";
        const std::string id = client.submit(request);
        StreamItem item = client.recv(id);
        while (!item.done) item = client.recv(id);
        CHECK(item.error == "vocoder: not implemented" && item.error_kind == ErrorKind::NotImplemented);
    }

    // A runner refuses one request, in its prefill or later: that one ends with the reason and
    // the field, those of the same batch go on, and its slots are free again.
    for (const int refuse_at : {0, 2}) {
        FakeTts model;
        model.slots = 2;
        PipelineRunner runner(model);
        Client client(runner);
        const auto submit = [&](const char * name, ParamValue value) {
            OmniRequest request;
            request.inputs.text  = "abcd";
            request.params[name] = std::move(value);
            return client.submit(request);
        };
        g_refused_among = 0;
        runner.start();
        const std::string other = submit("until_refusal", true), refused = submit("refuse_at", refuse_at);
        StreamItem item = client.recv(refused);
        while (!item.done) item = client.recv(refused);
        CHECK(item.error == "'input' is too long" && item.error_kind == ErrorKind::BadRequest && item.error_param == "input");
        CHECK(collect(client, other).pcm.size() == 50);
        CHECK(g_refused_among == 2);
        for (int i = 0; i < 3; ++i) {
            const std::string again = submit("refuse_at", refuse_at);
            while (!client.recv(again).done) {}
        }
        CHECK(speech(client, "abcd").size() == 50);
    }

    // the model refuses a request, or a session, before it is one
    {
        FakeTts model;
        PipelineRunner runner(model);
        runner.start();
        Client client(runner);
        OmniRequest request;
        request.inputs.text     = "abcd";
        request.params["steps"] = 0;
        for (const bool session : {false, true}) {
            std::string param;
            try {
                if (session) client.open_session(request);
                else         client.submit(request);
            } catch (const BadRequest & e) {
                param = e.param;
            }
            CHECK(param == "steps");
        }
        request.params["steps"] = 1;
        CHECK(collect(client, client.submit(request)).pcm.size() == 10);
    }

    // ASR, streamed in: open_session / append_session / close_session, concurrent sessions
    {
        FakeAsr model;
        PipelineRunner runner(model);
        runner.start();
        Client client(runner);

        const std::string a = client.open_session();
        const std::string b = client.open_session();
        client.append_session(a, pcm(5));
        client.append_session(b, pcm(8));
        client.append_session(a, pcm(5));
        client.append_session(b, pcm(8));
        client.append_session(a, pcm(2));
        client.close_session(a);
        client.close_session(b);

        auto read_text = [&](const std::string & id) {
            std::string text;
            for (;;) {
                const StreamItem item = client.recv(id);
                CHECK(item.error.empty());
                text += item.data.text;
                if (item.done) return text;
            }
        };
        CHECK(read_text(b) == "abcd"); // 16 samples, chunks of 4
        CHECK(read_text(a) == "abc");  // 12 samples

        // a session's parameters are those it was opened with
        OmniRequest upper;
        upper.params["upper"] = true;
        const std::string c = client.open_session(upper);
        client.append_session(c, pcm(4));
        client.append_session(c, pcm(4));
        client.close_session(c);
        CHECK(read_text(c) == "AB");

        CHECK(transcription(client, pcm(8).pcm) == "ab");
    }

    // abort ends the request right away
    {
        FakeAsr model;
        PipelineRunner runner(model);
        runner.start();
        Client client(runner);

        const std::string id = client.open_session();
        client.append_session(id, pcm(4));
        CHECK(client.abort(id));
        StreamItem item = client.recv(id);
        while (!item.done) item = client.recv(id);
        CHECK(item.error == "aborted" && item.error_kind == ErrorKind::Aborted);
        CHECK(!client.abort(id));
    }
    // a model's own scheduler: two streams share every batch; one alone still finishes
    {
        PairedAsr model;
        CHECK(std::string(stage_scheduler(model, model.pipeline_config().stages[0])->name()) == "paired_asr_session_scheduler");
        CHECK(refusal(FakeAsr{}).empty());
        CHECK(refusal(NoSchedulerAsr{}).find("no scheduler of the model's own") != std::string::npos);
        CHECK(refusal(MismatchedAsr{}).find("does not derive from session_scheduler") != std::string::npos);
        CHECK(refusal(MisnamedAsr{}).find("'pair_scheduler' is not named <model>_asr_session_scheduler") != std::string::npos);
        CHECK(refusal(DefaultParamsAsr{}).find("has chunk 1, the stage's 4; build it from stage.params") != std::string::npos);
        PipelineRunner runner(model);
        runner.start();
        Client client(runner);

        g_max_asr_batch = 0;
        const std::string a = client.open_session();
        const std::string b = client.open_session();
        client.append_session(a, pcm(8));
        client.append_session(b, pcm(8));
        client.close_session(a);
        client.close_session(b);
        CHECK(collect(client, a).text == "ab");
        CHECK(collect(client, b).text == "ab");
        CHECK(g_max_asr_batch == 2);

        const auto start = std::chrono::steady_clock::now();
        CHECK(transcription(client, std::vector<float>(4, 0.1f)) == "a"); // waits for a partner, then runs
        CHECK(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(150));
    }

    // engine args: --<task>.engine.<key> N, parsed and refused
    {
        CHECK(is_engine_flag("--asr.engine.max_slots") && is_engine_flag("--asr.engin.max_slots"));
        CHECK(!is_engine_flag("--max-running-requests") && !is_engine_flag("speech.wav") && !is_engine_flag("--"));
        TaskEngineArgs args;
        set_engine_arg(args, "--asr.engine.max_slots", "1024");
        set_engine_arg(args, "--asr.engine.max_batch_size", "256");
        set_engine_arg(args, "--tts.engine.max_batch_size", "4");
        set_engine_arg(args, "--s2s.engine.max_slots", "3");
        CHECK(args.asr.max_slots == 1024 && args.asr.max_batch_size == 256);
        CHECK(!args.tts.max_slots && args.tts.max_batch_size == 4);
        CHECK(args.s2s.max_slots == 3 && !args.s2s.max_batch_size);
        CHECK(&args.of(Task::ASR) == &args.asr && &args.of(Task::TTS) == &args.tts && &args.of(Task::S2S) == &args.s2s);

        auto set = [&](const char * flag, const char * value) {
            return invalid([&] { set_engine_arg(args, flag, value); });
        };
        CHECK(has(set("--asr.engin.max_slots", "8"), "unknown option --asr.engin.max_slots; per-task engine flags"));
        CHECK(has(set("--asr.engine", "8"), "unknown option --asr.engine;"));
        CHECK(has(set("--asr.engine.max_slots.x", "8"), "unknown option --asr.engine.max_slots.x;"));
        CHECK(has(set("--vad.engine.max_slots", "8"), "--vad.engine.max_slots: unknown task 'vad' (tasks: asr, tts, s2s)"));
        CHECK(has(set("--asr.engine.max_batch_seqs", "8"),
                  "--asr.engine.max_batch_seqs: unknown key 'max_batch_seqs' (keys: max_slots, max_batch_size)"));
        CHECK(has(set("--asr.engine.max_batch_units", "8"), "unknown key 'max_batch_units'"));
        for (const char * bad : {"0", "-1", "", "8x", "1.5", "99999999999"}) {
            CHECK(has(set("--asr.engine.max_slots", bad), "--asr.engine.max_slots takes a positive integer, got '"));
        }
        CHECK(args.asr.max_slots == 1024); // a refused value changes nothing

        CHECK(invalid([&] { check_engine_args(args, {Task::ASR, Task::TTS, Task::S2S}); }).empty());
        CHECK(invalid([&] { check_engine_args(args, {Task::ASR, Task::S2S}); }) == "--tts.engine.* is set, but no tts model is loaded");
        CHECK(invalid([&] { check_engine_args(args, {Task::ASR, Task::TTS}); }) == "--s2s.engine.* is set, but no s2s model is loaded");
        CHECK(invalid([&] { check_engine_args(args, {}); }) == "--asr.engine.* is set, but no asr model is loaded");
        CHECK(invalid([&] { check_engine_args(TaskEngineArgs{}, {}); }).empty());
    }

    // engine args go to every stage of a model of their task, and to no other
    {
        FakeTts model;
        const PipelineConfig own = model.pipeline_config();
        TaskEngineArgs       args;
        args.asr.max_slots      = 2; // another task's: no effect
        args.tts.max_batch_size = 3;
        PipelineConfig config = resolve_pipeline_config(model, args);
        CHECK(config.stages.size() == 3);
        for (size_t i = 0; i < config.stages.size(); ++i) {
            const SchedulerParams &p = config.stages[i].params, &o = own.stages[i].params;
            CHECK(p.max_batch_size == 3);
            CHECK(p.max_slots == o.max_slots && p.max_batch_units == o.max_batch_units && p.chunk == o.chunk &&
                  p.first_chunk == o.first_chunk && p.prefill_chunk == o.prefill_chunk);
        }
        args.tts.max_slots = 8;
        for (const StageConfig & s : resolve_pipeline_config(model, args).stages) CHECK(s.params.max_slots == 8);

        // none given: the model's own
        for (size_t i = 0; i < own.stages.size(); ++i) {
            CHECK(resolve_pipeline_config(model).stages[i].params.max_batch_size == own.stages[i].params.max_batch_size);
        }
        CHECK(describe_limits(own.stages[0].params) == "max_slots 64, max_batch_size 16, max_batch_units 4096");

        // set in code rather than parsed: still refused
        TaskEngineArgs zero;
        zero.tts.max_slots = 0;
        CHECK(invalid([&] { resolve_pipeline_config(model, zero); }) == "engine arg max_slots must be at least 1, got 0");
    }

    // the stages run with them: batches of one, and one slot that the sessions take in turn
    {
        FakeAsr        model;
        TaskEngineArgs args;
        args.asr.max_slots      = 1;
        args.asr.max_batch_size = 1;
        PipelineRunner runner(model, args);
        CHECK(runner.config().stages[0].params.max_slots == 1 && runner.config().stages[0].params.max_batch_size == 1);
        runner.start();
        Client client(runner);
        g_max_asr_batch = 0;
        const std::string a = client.open_session();
        const std::string b = client.open_session();
        client.append_session(a, pcm(8));
        client.append_session(b, pcm(8));
        client.close_session(a);
        client.close_session(b);
        CHECK(collect(client, a).text == "ab");
        CHECK(collect(client, b).text == "ab");
        CHECK(g_max_asr_batch == 1);
    }

    // Audio accounting. Every sample received is processed, dropped or backlog, and what a
    // runner says of its progress reaches the counters, and the client that asked for it.
    {
        ProgressAsr model;
        PipelineRunner runner(model);
        runner.start();
        Client client(runner);
        auto received  = [] { return audio_samples("vwedjat_audio_input_seconds_total"); };
        auto processed = [] { return audio_samples("vwedjat_audio_processed_seconds_total"); };
        auto dropped   = [] { return audio_samples("vwedjat_audio_dropped_seconds_total"); };
        auto backlog   = [] { return audio_samples("vwedjat_audio_backlog_seconds"); };
        OmniRequest progress;
        progress.report_progress = true;

        // a silent stream: no text, and still an item each time more audio is done
        g_claim = 1;
        g_text  = false;
        std::string id = client.open_session(progress);
        client.append_session(id, pcm(4));
        StreamItem item = client.recv(id);
        CHECK(item.data.empty() && !item.done && item.audio_done == 4);
        CHECK(near(processed(), 4) && near(backlog(), 0));
        client.append_session(id, pcm(6)); // a chunk of 4, and 2 that wait for the end
        item = client.recv(id);
        CHECK(item.audio_done == 8 && near(processed(), 8) && near(backlog(), 2));
        client.close_session(id);
        int64_t last = 8;
        for (item = client.recv(id); ; item = client.recv(id)) {
            CHECK(item.error.empty() && item.audio_done >= last);
            last = item.audio_done;
            if (item.done) break;
        }
        CHECK(last == 10 && near(received(), 10) && near(processed(), 10) && near(backlog(), 0) && near(dropped(), 0));

        // the same without asking: the counters move, the client gets only the end
        id = client.open_session();
        client.append_session(id, pcm(8));
        client.close_session(id);
        item = client.recv(id);
        CHECK(item.done && item.audio_done == -1 && near(processed(), 18) && near(backlog(), 0));

        // a runner that says nothing: its audio is backlog until the request completes
        g_claim = 0;
        g_text  = true;
        id = client.open_session();
        client.append_session(id, pcm(8));
        CHECK(client.recv(id).data.text == "a" && client.recv(id).data.text == "a"); // both chunks ran
        CHECK(near(processed(), 18) && near(backlog(), 8));
        client.close_session(id);
        CHECK(client.recv(id).done && near(processed(), 26) && near(backlog(), 0));

        // one that says too much: never more than was received
        g_claim = 2;
        id = client.open_session(progress);
        client.append_session(id, pcm(4));
        item = client.recv(id);
        CHECK(item.audio_done == 4 && near(processed(), 30) && near(backlog(), 0));
        client.close_session(id);
        while (!item.done) item = client.recv(id);

        // aborted with audio not done: dropped, not processed
        g_claim = 0;
        id = client.open_session();
        client.append_session(id, pcm(4));
        CHECK(client.recv(id).data.text == "a");
        CHECK(client.abort(id));
        while (!item.done || item.error.empty()) item = client.recv(id);
        CHECK(near(processed(), 30) && near(dropped(), 4) && near(backlog(), 0));

        // failed halfway: what was done stays processed, the rest is dropped
        g_claim = 1;
        id = client.open_session();
        client.append_session(id, pcm(4));
        CHECK(client.recv(id).data.text == "a");
        StagePayload bad;
        bad.pcm.assign(4, 0.95f);
        client.append_session(id, bad);
        item = client.recv(id);
        CHECK(item.done && item.error_kind == ErrorKind::Internal);
        CHECK(near(processed(), 34) && near(dropped(), 8) && near(backlog(), 0));
        CHECK(near(received(), processed() + dropped() + backlog()));
        g_claim = 0;
    }
    return 0;
}
