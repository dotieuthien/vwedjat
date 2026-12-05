// Nemotron 3.5 ASR Streaming 0.6B: cache-aware FastConformer encoder + RNNT head.
//
// Pipeline:  asr [session]  PCM chunk -> Encoder (cache per slot) -> Decoder (RNNT greedy) -> text
//
// Checkpoints:
//   - GGUF from NeMo-Speech.cpp: https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/conversion/asr.py
//   - safetensors folder: config.json = the NeMo model config as JSON (TODO: export script)

#include "models/nemotron_asr/nemotron_asr.hpp"

#include <vwedjat/model.hpp>

#include "core/model_file.hpp"

#include <stdexcept>

namespace vwedjat {
namespace nemotron_asr {
namespace {

//
// hparams
//

//                      GGUF                                 config.json
const Key kArch        {"general.architecture",              "target"};
const Key kHead        {"asr.head_type",                     nullptr};
const Key kSampleRate  {"asr.preprocessor.sample_rate",      "preprocessor.sample_rate"};
const Key kMels        {"asr.preprocessor.features",         "preprocessor.features"};
const Key kLayers      {"asr.encoder.n_layers",              "encoder.n_layers"};
const Key kEmbd        {"asr.encoder.d_model",               "encoder.d_model"};
const Key kSubsampling {"asr.encoder.subsampling_factor",    "encoder.subsampling_factor"};
const Key kCache       {"asr.encoder.cache_supported",       nullptr};
const Key kAttStyle    {nullptr,                             "encoder.att_context_style"};
const Key kRightCtx    {"asr.encoder.train_right_ctx",       "encoder.att_context_size.1"};
const Key kVocab       {"asr.rnnt.vocab_size",               "decoder.vocab_size"};
const Key kPrompts     {"asr.rnnt.num_prompts",              "num_prompts"};

bool matches(const ModelFile & file) {
    if (file.format() == Format::GGUF) {
        return file.get_str(kArch, "") == "asr" && file.get_str(kHead, "") == "rnnt";
    }
    // NeMo config: target = "nemo.collections.asr.models.EncDecRNNTBPEModel" (or a subclass)
    return file.get_str(kArch, "").find("RNNT") != std::string::npos;
}

Params load_params(const ModelFile & file) {
    Params p;
    p.sample_rate   = file.get_u32(kSampleRate);
    p.n_mels        = file.get_u32(kMels);
    p.n_layer       = file.get_u32(kLayers);
    p.n_embd        = file.get_u32(kEmbd);
    p.subsampling   = file.get_u32(kSubsampling);
    p.right_context = file.get_u32(kRightCtx, 0);
    p.vocab_size    = file.get_u32(kVocab);
    p.n_prompts     = file.get_u32(kPrompts, 0);
    p.hop_length    = p.sample_rate / 100; // TODO: read the window stride (10 ms in every Nemotron config)

    // the one hparam spelled differently in the two formats
    const bool streaming = file.format() == Format::GGUF
        ? file.get_bool(kCache, false)
        : file.get_str(kAttStyle, "") == "chunked_limited";

    if (!streaming) {
        throw std::runtime_error("nemotron-asr: expected a cache-aware (streaming) checkpoint");
    }
    if (p.sample_rate == 0 || p.n_mels == 0 || p.subsampling == 0) {
        throw std::runtime_error("nemotron-asr: invalid audio hparams");
    }
    return p;
}

//
// stage runner
//

// Each item is one PCM chunk of one stream; item.slot picks that stream's caches.
// Output: the text decoded from that chunk.
class AsrModelRunner : public ModelRunner {
public:
    explicit AsrModelRunner(const Params & p) : encoder_(p), decoder_(p) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        for (const auto & item : batch.items) {
            if (item.pos == 0) { // first chunk of a new stream in this slot
                encoder_.reset_slot(item.slot);
                decoder_.reset_slot(item.slot);
            }
        }

        encoder_.forward(batch, inputs);
        const auto tokens = decoder_.greedy(batch);

        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload text;
            text.text = decoder_.detokenize(tokens[i]);
            out.push_back({batch.items[i].id, std::move(text), false});
        }
        return out;
    }

private:
    Encoder encoder_;
    Decoder decoder_;
};

//
// model
//

class NemotronAsr : public Model {
public:
    explicit NemotronAsr(const ModelFile & file)
        : p_(load_params(file)), n_tensors_(file.tensors().size()) {}

    const char * arch() const override { return "nemotron-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return p_.sample_rate; }

    std::string describe() const override {
        return std::to_string(p_.n_layer) + " layers, d_model " + std::to_string(p_.n_embd) +
               ", vocab " + std::to_string(p_.vocab_size) +
               ", chunk " + std::to_string(p_.chunk_frames()) + " mel frames (" +
               std::to_string(p_.chunk_samples()) + " samples), " +
               std::to_string(p_.n_prompts) + " language prompts, " +
               std::to_string(n_tensors_) + " tensors";
    }

    PipelineConfig pipeline_config() const override {
        SchedulerParams asr; // units: PCM samples in, text bytes out
        asr.chunk = p_.chunk_samples();
        // TODO: the first chunk is 1 + subsampling * right_context mel frames;
        // needs first_chunk support in StreamScheduler
        return {{
            {"asr", SchedulerKind::Session, asr, ""},
        }};
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "asr") return std::make_unique<AsrModelRunner>(p_);
        throw std::invalid_argument("nemotron-asr has no stage " + stage.name);
    }

private:
    Params p_;
    size_t n_tensors_;
    // TODO: weights, shared by the runners
};

} // namespace
} // namespace nemotron_asr

std::unique_ptr<Model> load_nemotron_asr(const ModelFile & file) {
    return nemotron_asr::matches(file) ? std::make_unique<nemotron_asr::NemotronAsr>(file) : nullptr;
}

} // namespace vwedjat
