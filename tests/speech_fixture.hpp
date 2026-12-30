#pragma once

// A TTS model without a network, for the tests of the speech endpoints.

#include <vwedjat/vwedjat.hpp>

#include "serve/api/openai_api.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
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

constexpr int kRate = 24000;

inline std::mutex       g_mu;
// what the runner was given for the last request
inline RequestParams    g_params;
inline SpeakerReference g_speaker; // empty: none

// Text in, a quarter of a second of audio per letter, one letter a step. A '!' fails, a '?' is refused.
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
                g_params  = *item.params;
                g_speaker = item.speaker ? *item.speaker : SpeakerReference{};
                out.push_back({item.id, {}, false});
                continue;
            }
            const char c = text.front();
            text.erase(0, 1);
            if (c == '!') throw std::runtime_error("speller: cannot open /secret/kernel.bin");
            if (c == '?') {
                out.push_back({item.id});
                out.back().error = BadRequest("input", "speller does not say '?'");
                continue;
            }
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

    void check_request(const OmniRequest & request) const override {
        if (check) check(request);
    }

    SpeechSupport support;
    std::function<void(const OmniRequest &)> check;
};

inline ServedModel serve_speller(const char * name, SpeechSupport support, std::function<void(const OmniRequest &)> check = nullptr) {
    ServedModel m;
    auto model     = std::make_unique<Speller>();
    model->support = std::move(support);
    model->check   = std::move(check);
    m.name   = name;
    m.model  = std::move(model);
    m.runner = std::make_unique<PipelineRunner>(*m.model);
    m.runner->start();
    m.client = std::make_unique<Client>(*m.runner);
    return m;
}
