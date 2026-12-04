// Runs a CosyVoice3-shaped pipeline with fake runners to check how sessions flow
// through stages: preprocessing [Fifo] -> llm [Continuous] -> vocoder [VocoderStream].

#include <vwedjat/pipeline.hpp>

#include <cstdio>
#include <cstdlib>

using namespace vwedjat;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

// 2 text bytes -> 1 text token
struct FakePreprocessing : StageRunner {
    std::vector<StageOutput> run(const Batch & batch) override {
        std::vector<StageOutput> out;
        for (const auto & item : batch.items) out.push_back({item.id, item.n_units / 2, false});
        return out;
    }
};

// prefill emits nothing; each decode step emits 1 speech token; stops after 5
struct FakeLlm : StageRunner {
    int64_t n_prefilled = 0;
    std::vector<StageOutput> run(const Batch & batch) override {
        std::vector<StageOutput> out;
        for (const auto & item : batch.items) {
            if (item.phase == Phase::Prefill) {
                n_prefilled += item.n_units;
                out.push_back({item.id, 0, false});
            } else {
                out.push_back({item.id, 1, item.pos + 1 == 5});
            }
        }
        return out;
    }
};

// 1 speech token -> 10 samples
struct FakeVocoder : StageRunner {
    std::vector<StageOutput> run(const Batch & batch) override {
        std::vector<StageOutput> out;
        for (const auto & item : batch.items) out.push_back({item.id, item.n_units * 10, false});
        return out;
    }
};

int main() {
    SchedulerParams voc;
    voc.first_chunk = 2;
    voc.chunk       = 4;
    const PipelineSpec spec = {{
        {"preprocessing", SchedulerKind::Fifo,          {}, "llm"},
        {"llm",           SchedulerKind::Continuous,    {}, "vocoder"},
        {"vocoder",       SchedulerKind::VocoderStream, voc, ""},
    }};

    auto llm = std::make_unique<FakeLlm>();
    FakeLlm * llm_ptr = llm.get();
    std::map<std::string, std::unique_ptr<StageRunner>> runners;
    runners["preprocessing"] = std::make_unique<FakePreprocessing>();
    runners["llm"]           = std::move(llm);
    runners["vocoder"]       = std::make_unique<FakeVocoder>();
    Pipeline pipeline(spec, std::move(runners));

    const SessionId s = pipeline.open();
    pipeline.append(s, 8); // 8 text bytes
    pipeline.close(s);

    int steps = 0;
    while (!pipeline.status(s).done && steps < 100) {
        pipeline.step();
        steps++;
    }

    CHECK(pipeline.status(s).done);
    CHECK(llm_ptr->n_prefilled == 4);         // 8 bytes -> 4 tokens
    CHECK(pipeline.status(s).n_output == 50); // 5 speech tokens -> 50 samples
    CHECK(!pipeline.step());                  // everything idle
    return 0;
}
