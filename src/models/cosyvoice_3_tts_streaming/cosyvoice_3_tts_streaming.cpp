// Fun-CosyVoice3 TTS (FunAudioLLM/Fun-CosyVoice3-0.5B-2512 on Hugging Face).
//
// Pipeline (same stages as sglang-omni's fun_cosyvoice3):
//   preprocessing [simple]         text -> Frontend -> text tokens
//   tts_engine    [omni]           text tokens -> Llm -> speech tokens (autoregressive)
//   vocoder       [streaming_vocoder]  speech tokens -> Flow (mel) -> HiFT -> PCM
//
// Checkpoints: no upstream GGUF or safetensors export yet. The keys below are
// what our converter must write (TODO: scripts/convert_cosyvoice3.py, both formats).

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/model_loader.hpp"

#include <ggml-backend.h>

#include <stdexcept>

namespace vwedjat {
namespace cosyvoice_3_tts_streaming {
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

bool matches(const ModelLoader & ml) {
    return ml.get_str(kArch, "") == "cosyvoice3";
}

Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate       = ml.get_u32(kSampleRate);
    p.n_layer           = ml.get_u32(kLayers);
    p.n_embd            = ml.get_u32(kEmbd);
    p.speech_vocab_size = ml.get_u32(kSpeechVocab);
    p.token_rate        = ml.get_u32(kTokenRate);
    if (p.sample_rate == 0 || p.token_rate == 0) {
        throw std::runtime_error("cosyvoice-3-tts-streaming: invalid audio hparams");
    }
    return p;
}

//
// stage runners
//

// Whole requests: text in, text tokens out.
class CosyVoice3PreprocessingModelRunner : public ModelRunner {
public:
    explicit CosyVoice3PreprocessingModelRunner(const Params & p) : frontend_(p) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload tokens;
            tokens.tokens = frontend_.tokenize(inputs[i].text);
            out.push_back({batch.items[i].id, std::move(tokens), false});
        }
        return out;
    }

private:
    Frontend frontend_;
};

// Prefill items: text tokens into the KV cache of item.slot. Decode items: one speech token each.
class CosyVoice3TtsEngineModelRunner : public ModelRunner {
public:
    explicit CosyVoice3TtsEngineModelRunner(const Params & p) : llm_(p) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        for (const auto & item : batch.items) {
            if (slots_.is_new(item.slot, item.id)) {
                llm_.reset_slot(item.slot);
            }
        }

        const auto tokens = llm_.forward(batch, inputs);

        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            if (item.phase == Phase::Prefill) {
                out.push_back({item.id, {}, false});
            } else if (llm_.is_end_of_speech(tokens[i])) {
                out.push_back({item.id, {}, true}); // the vocoder gets the close
            } else {
                StagePayload speech;
                speech.tokens = {tokens[i]};
                out.push_back({item.id, std::move(speech), false});
            }
        }
        return out;
    }

private:
    Llm          llm_;
    SlotRequests slots_;
};

// Chunks of speech tokens in, PCM out; item.slot holds the Flow / HiFT causal state.
class CosyVoice3VocoderModelRunner : public ModelRunner {
public:
    explicit CosyVoice3VocoderModelRunner(const Params & p) : flow_(p), hift_(p) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) { // TODO: batch the items in one graph
            const auto & item = batch.items[i];
            if (slots_.is_new(item.slot, item.id)) {
                flow_.reset_slot(item.slot);
                hift_.reset_slot(item.slot);
            }
            StagePayload audio;
            audio.pcm = hift_.forward(item.slot, flow_.forward(item.slot, inputs[i].tokens));
            out.push_back({item.id, std::move(audio), false});
        }
        return out;
    }

private:
    Flow         flow_;
    HiFT         hift_;
    SlotRequests slots_;
};

//
// schedulers: the core ones as they are, for now
//

class CosyVoice3PreprocessingSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "cosyvoice3_preprocessing_simple_scheduler"; }
};

class CosyVoice3TtsEngineOmniScheduler : public OmniScheduler {
public:
    using OmniScheduler::OmniScheduler;
    const char * name() const override { return "cosyvoice3_tts_engine_omni_scheduler"; }
};

class CosyVoice3VocoderStreamingVocoderScheduler : public StreamingVocoderScheduler {
public:
    using StreamingVocoderScheduler::StreamingVocoderScheduler;
    const char * name() const override { return "cosyvoice3_vocoder_streaming_vocoder_scheduler"; }
};

//
// model
//

class CosyVoice3 : public Model {
public:
    explicit CosyVoice3(const ModelLoader & ml)
        : p_(load_params(ml)), n_tensors_(ml.tensors().size()) {}

    const char * arch() const override { return "cosyvoice-3-tts-streaming"; }
    Task         task() const override { return Task::TTS; }
    uint32_t     sample_rate() const override { return p_.sample_rate; }
    ModelCapabilities capabilities() const override { return {false, false, true}; } // transcription, realtime, speech
    // TODO: speech_support(), once the runners read the recording: the checkpoint has no voice of
    // its own, so VoiceCloning with speech_reference_required and
    // speech_reference_text_excludes_instructions
    // TODO: check_request(), with speech_support(): the range of each parameter it lists and the
    // length of the recording. The engine stage refuses a prompt that does not fit its KV cache
    // (ModelRunnerOutput::error): only there is the text tokens

    std::string describe() const override {
        return "LLM " + std::to_string(p_.n_layer) + " layers, d_model " + std::to_string(p_.n_embd) +
               ", " + std::to_string(p_.speech_vocab_size) + " speech tokens at " +
               std::to_string(p_.token_rate) + " Hz, " + std::to_string(n_tensors_) + " tensors";
    }

    PipelineConfig pipeline_config() const override {
        // TODO: tune from benchmarks
        SchedulerParams pre;                  // units: text bytes in, text tokens out

        SchedulerParams tts;                  // units: text tokens in, speech tokens out
        tts.prefill_chunk = 256;              // prompts are short; keeps decode latency flat

        SchedulerParams voc;                  // units: speech tokens in, PCM samples out
        voc.first_chunk = p_.token_rate / 2;  // ~0.5 s of speech before the first audio
        voc.chunk       = p_.token_rate * 2;  // then ~2 s per step

        return {{
            {"preprocessing", SchedulerKind::Simple,           pre, "tts_engine"},
            {"tts_engine",    SchedulerKind::Omni,             tts, "vocoder"},
            {"vocoder",       SchedulerKind::StreamingVocoder, voc, ""},
        }};
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<CosyVoice3PreprocessingSimpleScheduler>(stage.params);
        if (stage.name == "tts_engine")    return std::make_unique<CosyVoice3TtsEngineOmniScheduler>(stage.params);
        if (stage.name == "vocoder")       return std::make_unique<CosyVoice3VocoderStreamingVocoderScheduler>(stage.params);
        throw std::invalid_argument("cosyvoice-3-tts-streaming has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<CosyVoice3PreprocessingModelRunner>(p_);
        if (stage.name == "tts_engine")    return std::make_unique<CosyVoice3TtsEngineModelRunner>(p_);
        if (stage.name == "vocoder")       return std::make_unique<CosyVoice3VocoderModelRunner>(p_);
        throw std::invalid_argument("cosyvoice-3-tts-streaming has no stage " + stage.name);
    }

private:
    Params p_;
    size_t n_tensors_;
    // TODO: weights, shared by the runners
};

} // namespace
} // namespace cosyvoice_3_tts_streaming

std::unique_ptr<Model> load_cosyvoice_3_tts_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    if (!cosyvoice_3_tts_streaming::matches(ml)) {
        return nullptr;
    }
    if (device) {
        // TODO: tensor names, once the converter and its format are defined
        throw NotImplemented("cosyvoice-3-tts-streaming: weight loading is not implemented yet (load with weights = false)");
    }
    return std::make_unique<cosyvoice_3_tts_streaming::CosyVoice3>(ml);
}

} // namespace vwedjat
