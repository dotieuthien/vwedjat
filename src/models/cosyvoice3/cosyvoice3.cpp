// CosyVoice3 TTS.
//
// Pipeline:
//   [preprocessing: Fifo]     text -> Frontend -> text tokens
//   [llm: Continuous]         text tokens -> Llm -> speech tokens (autoregressive)
//   [vocoder: VocoderStream]  speech tokens -> Flow (mel) -> HiFT -> PCM
//
// Checkpoints: no upstream GGUF or safetensors export yet. The keys below are
// what our converter must write (TODO: scripts/convert_cosyvoice3.py, both formats).

#include "models/cosyvoice3/cosyvoice3.hpp"

#include <vwedjat/model.hpp>

#include "core/model_file.hpp"

#include <stdexcept>

namespace vwedjat {
namespace cosyvoice3 {
namespace {

//
// hparams
//

//                      GGUF                                  config.json
const Key kArch        {"general.architecture",               "model_type"};
const Key kSampleRate  {"cosyvoice3.sample_rate",             "sample_rate"};
const Key kLayers      {"cosyvoice3.llm.n_layer",             "llm.n_layer"};
const Key kEmbd        {"cosyvoice3.llm.n_embd",              "llm.n_embd"};
const Key kSpeechVocab {"cosyvoice3.llm.speech_vocab_size",   "llm.speech_vocab_size"};
const Key kTokenRate   {"cosyvoice3.token_rate",              "token_rate"};

bool matches(const ModelFile & file) {
    return file.get_str(kArch, "") == "cosyvoice3";
}

Params load_params(const ModelFile & file) {
    Params p;
    p.sample_rate       = file.get_u32(kSampleRate);
    p.n_layer           = file.get_u32(kLayers);
    p.n_embd            = file.get_u32(kEmbd);
    p.speech_vocab_size = file.get_u32(kSpeechVocab);
    p.token_rate        = file.get_u32(kTokenRate);
    if (p.sample_rate == 0 || p.token_rate == 0) {
        throw std::runtime_error("cosyvoice3: invalid audio hparams");
    }
    return p;
}

//
// stage runners
//

// Whole requests: item.n_units text bytes.
class PreprocessingRunner : public StageRunner {
public:
    explicit PreprocessingRunner(const Params & p) : frontend_(p) {}

    std::vector<StageOutput> run(const Batch & batch) override {
        (void) batch;
        // TODO: once the pipeline carries payloads:
        //   for each item: tokens = frontend_.tokenize(text) -> StageOutput{id, tokens.size()}
        throw std::logic_error("cosyvoice3: preprocessing stage needs text payloads");
    }

private:
    Frontend frontend_;
};

// Prefill items: text tokens into the KV cache of item.slot. Decode items: one speech token each.
class LlmRunner : public StageRunner {
public:
    explicit LlmRunner(const Params & p) : llm_(p) {}

    std::vector<StageOutput> run(const Batch & batch) override {
        for (const auto & item : batch.items) {
            if (item.phase == Phase::Prefill && item.pos == 0) {
                llm_.reset_slot(item.slot);
            }
        }

        const auto tokens = llm_.forward(batch);

        std::vector<StageOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            if (item.phase == Phase::Prefill) {
                out.push_back({item.id, 0, false});
            } else {
                // TODO: hand tokens[i] to the vocoder stage with the payload
                out.push_back({item.id, 1, llm_.is_end_of_speech(tokens[i])});
            }
        }
        return out;
    }

private:
    Llm llm_;
};

// Chunks of speech tokens; item.slot holds the Flow / HiFT causal state.
class VocoderRunner : public StageRunner {
public:
    explicit VocoderRunner(const Params & p) : flow_(p), hift_(p) {}

    std::vector<StageOutput> run(const Batch & batch) override {
        (void) batch;
        // TODO: once the pipeline carries payloads, for each item:
        //   if item.pos == 0: flow_.reset_slot(slot), hift_.reset_slot(slot)
        //   mel = flow_.forward(slot, tokens); pcm = hift_.forward(slot, mel)
        //   StageOutput{id, pcm.size()}
        throw std::logic_error("cosyvoice3: vocoder stage needs token payloads");
    }

private:
    Flow flow_;
    HiFT hift_;
};

//
// model
//

class CosyVoice3 : public Model {
public:
    explicit CosyVoice3(const ModelFile & file)
        : p_(load_params(file)), n_tensors_(file.tensors().size()) {}

    const char * arch() const override { return "cosyvoice3"; }
    Task         task() const override { return Task::TTS; }
    uint32_t     sample_rate() const override { return p_.sample_rate; }

    std::string describe() const override {
        return "LLM " + std::to_string(p_.n_layer) + " layers, d_model " + std::to_string(p_.n_embd) +
               ", " + std::to_string(p_.speech_vocab_size) + " speech tokens at " +
               std::to_string(p_.token_rate) + " Hz, " + std::to_string(n_tensors_) + " tensors";
    }

    PipelineSpec pipeline() const override {
        // TODO: tune from benchmarks
        SchedulerParams pre;                  // units: text bytes in, text tokens out

        SchedulerParams llm;                  // units: text tokens in, speech tokens out
        llm.prefill_chunk = 256;              // prompts are short; keeps decode latency flat

        SchedulerParams voc;                  // units: speech tokens in, PCM samples out
        voc.first_chunk = p_.token_rate / 2;  // ~0.5 s of speech before the first audio
        voc.chunk       = p_.token_rate * 2;  // then ~2 s per step

        return {{
            {"preprocessing", SchedulerKind::Fifo,          pre, "llm"},
            {"llm",           SchedulerKind::Continuous,    llm, "vocoder"},
            {"vocoder",       SchedulerKind::VocoderStream, voc, ""},
        }};
    }

    std::unique_ptr<StageRunner> create_runner(const std::string & stage) const override {
        if (stage == "preprocessing") return std::make_unique<PreprocessingRunner>(p_);
        if (stage == "llm")           return std::make_unique<LlmRunner>(p_);
        if (stage == "vocoder")       return std::make_unique<VocoderRunner>(p_);
        throw std::invalid_argument("cosyvoice3 has no stage " + stage);
    }

private:
    Params p_;
    size_t n_tensors_;
    // TODO: weights, shared by the runners
};

} // namespace
} // namespace cosyvoice3

std::unique_ptr<Model> load_cosyvoice3(const ModelFile & file) {
    return cosyvoice3::matches(file) ? std::make_unique<cosyvoice3::CosyVoice3>(file) : nullptr;
}

} // namespace vwedjat
