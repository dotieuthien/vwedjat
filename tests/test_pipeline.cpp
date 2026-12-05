// Runs real pipelines (one thread per stage) with fake model runners, through the Client:
// a CosyVoice3-shaped TTS pipeline and a streaming ASR one.

#include <vwedjat/client.hpp>
#include <vwedjat/pipeline.hpp>

#include <cstdio>
#include <cstdlib>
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
            StagePayload tokens;
            tokens.tokens.assign(inputs[i].text.size() / 2, 7);
            out.push_back({batch.items[i].id, tokens, false});
        }
        return out;
    }
};

// prefill emits nothing; each decode step emits 1 speech token; stops after 5
struct FakeTtsEngine : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            if (item.phase == Phase::Prefill) {
                CHECK(int64_t(inputs[i].tokens.size()) == item.n_units);
                out.push_back({item.id, {}, false});
            } else {
                StagePayload speech;
                speech.tokens = {int32_t(item.pos)};
                out.push_back({item.id, speech, item.pos + 1 == 5});
            }
        }
        return out;
    }
};

// 1 speech token -> 10 samples; throws on a token when `fail`
struct FakeVocoder : ModelRunner {
    bool fail = false;
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (fail) throw std::logic_error("not implemented");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload audio;
            audio.pcm.assign(inputs[i].tokens.size() * 10, 0.5f);
            out.push_back({batch.items[i].id, audio, false});
        }
        return out;
    }
};

struct FakeTts : Model {
    bool vocoder_fails = false;

    const char * arch() const override { return "fake-tts"; }
    Task         task() const override { return Task::TTS; }
    uint32_t     sample_rate() const override { return 24000; }
    std::string  describe() const override { return ""; }
    PipelineConfig pipeline_config() const override {
        SchedulerParams voc;
        voc.first_chunk = 2;
        voc.chunk       = 4;
        return {{
            {"preprocessing", SchedulerKind::Simple,           {},  "tts_engine"},
            {"tts_engine",    SchedulerKind::Omni,             {},  "vocoder"},
            {"vocoder",       SchedulerKind::StreamingVocoder, voc, ""},
        }};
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

struct FakeAsrRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            CHECK(!inputs[i].pcm.empty());
            StagePayload text;
            text.text = std::string(1, char('a' + batch.items[i].pos / 4));
            out.push_back({batch.items[i].id, text, false});
        }
        return out;
    }
};

struct FakeAsr : Model {
    const char * arch() const override { return "fake-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return 16000; }
    std::string  describe() const override { return ""; }
    PipelineConfig pipeline_config() const override {
        SchedulerParams p;
        p.chunk = 4;
        return {{{"asr", SchedulerKind::Session, p, ""}}};
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<FakeAsrRunner>();
    }
};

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

static StagePayload pcm(size_t n) {
    StagePayload p;
    p.pcm.assign(n, 0.1f);
    return p;
}

int main() {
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
        CHECK(item.error == "aborted");
        CHECK(!client.abort(id));
    }
    return 0;
}
