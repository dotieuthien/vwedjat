// Nemotron 3.5 ASR Streaming 0.6B: cache-aware FastConformer encoder + RNNT head.
//
// Pipeline:  asr [session]  PCM chunk -> Encoder (cache per slot) -> Decoder (RNNT greedy) -> text
//
// Checkpoints:
//   - GGUF from NeMo-Speech.cpp (https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/conversion/asr.py).
//     NVIDIA publishes one: nemotron-3.5-asr-streaming-0.6b.q8_0.gguf in
//     https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
//   - safetensors folder: config.json = the NeMo model config as JSON. hparams only:
//     TODO: weights (the official model.safetensors uses transformers names and config)

#include "models/nemotron_asr/nemotron_asr.hpp"

#include <vwedjat/model.hpp>

#include "core/model_loader.hpp"
#include "core/weights.hpp"

#include <cmath>
#include <stdexcept>

namespace vwedjat {
namespace nemotron_asr {
namespace {

//
// hparams
//

//                      GGUF                                        config.json
const Key kArch        {"general.architecture",                     "target"};
const Key kHead        {"asr.head_type",                            nullptr};
const Key kSampleRate  {"asr.preprocessor.sample_rate",             "preprocessor.sample_rate"};
const Key kMels        {"asr.preprocessor.features",                "preprocessor.features"};
const Key kFft         {"asr.preprocessor.n_fft",                   "preprocessor.n_fft"};
const Key kWinSize     {"asr.preprocessor.window_size",             "preprocessor.window_size"};   // seconds
const Key kWinStride   {"asr.preprocessor.window_stride",           "preprocessor.window_stride"}; // seconds
const Key kPreemph     {"asr.preprocessor.preemph",                 "preprocessor.preemph"};
const Key kDither      {"asr.preprocessor.dither",                  "preprocessor.dither"};
const Key kLayers      {"asr.encoder.n_layers",                     "encoder.n_layers"};
const Key kEmbd        {"asr.encoder.d_model",                      "encoder.d_model"};
const Key kHeads       {"asr.encoder.n_heads",                      "encoder.n_heads"};
const Key kFf          {"asr.encoder.d_ff",                         nullptr};
const Key kConvKernel  {"asr.encoder.conv_kernel_size",             "encoder.conv_kernel_size"};
const Key kSubsampling {"asr.encoder.subsampling_factor",           "encoder.subsampling_factor"};
const Key kSubChannels {"asr.encoder.subsampling_conv_channels",    "encoder.subsampling_conv_channels"};
const Key kPosEmbMax   {"asr.encoder.pos_emb_max_len",              "encoder.pos_emb_max_len"};
const Key kUseBias     {"asr.encoder.use_bias",                     "encoder.use_bias"};
const Key kConvNorm    {"asr.encoder.conv_norm",                    "encoder.conv_norm_type"};
const Key kQ8Layout    {"asr.encoder.q8_layout",                    nullptr};
const Key kQkvQ8Layout {"asr.encoder.qkv_q8_layout",                nullptr};
const Key kCache       {"asr.encoder.cache_supported",              nullptr};
const Key kAttStyle    {nullptr,                                    "encoder.att_context_style"};
const Key kLeftCtx     {"asr.encoder.train_left_ctx",               "encoder.att_context_size.0"};
const Key kRightCtx    {"asr.encoder.train_right_ctx",              "encoder.att_context_size.1"};
const Key kVocab       {"asr.rnnt.vocab_size",                      "decoder.vocab_size"};
const Key kBlank       {"asr.rnnt.blank_id",                        nullptr};
const Key kPredEmbd    {"asr.rnnt.pred_embed_dim",                  nullptr};
const Key kPredHidden  {"asr.rnnt.pred_hidden",                     nullptr};
const Key kPredLayers  {"asr.rnnt.pred_num_layers",                 nullptr};
const Key kJointDim    {"asr.rnnt.joint_dim",                       nullptr};
const Key kMaxSymbols  {"asr.rnnt.max_symbols_per_step",            nullptr};
const Key kPrompts     {"asr.rnnt.num_prompts",                     "num_prompts"};
const Key kPromptDict  {"asr.rnnt.prompt_dictionary",               nullptr};
const Key kTokVocab    {"asr.tokenizer.vocab",                      nullptr};

bool matches(const ModelLoader & file) {
    if (file.format() == Format::GGUF) {
        return file.get_str(kArch, "") == "asr" && file.get_str(kHead, "") == "rnnt";
    }
    // NeMo config: target = "nemo.collections.asr.models.EncDecRNNTBPEModel" (or a subclass)
    return file.get_str(kArch, "").find("RNNT") != std::string::npos;
}

// What the pipeline needs. The hparams that only shape the weights are optional
// here (0 when absent) and checked by load_weights().
Params load_params(const ModelLoader & file) {
    Params p;
    p.sample_rate   = file.get_u32(kSampleRate);
    p.n_mels        = file.get_u32(kMels);
    p.n_fft         = file.get_u32(kFft, 0);
    p.hop_length    = uint32_t(std::lround(file.get_f32(kWinStride, 0.01f) * float(p.sample_rate)));
    p.win_length    = uint32_t(std::lround(file.get_f32(kWinSize, 0.025f) * float(p.sample_rate)));
    p.preemph       = file.get_f32(kPreemph, 0.0f);
    p.dither        = file.get_f32(kDither, 0.0f);

    p.n_layer       = file.get_u32(kLayers);
    p.n_embd        = file.get_u32(kEmbd);
    p.n_head        = file.get_u32(kHeads, 0);
    p.n_ff          = file.get_u32(kFf, 0);
    p.conv_kernel   = file.get_u32(kConvKernel, 0);
    p.subsampling   = file.get_u32(kSubsampling);
    p.sub_channels  = file.get_u32(kSubChannels, 0);
    p.pos_emb_max   = file.get_u32(kPosEmbMax, 0);
    p.left_context  = file.get_u32(kLeftCtx, 0);
    p.right_context = file.get_u32(kRightCtx, 0);

    p.vocab_size    = file.get_u32(kVocab);
    p.blank_id      = file.get_u32(kBlank, p.vocab_size > 0 ? p.vocab_size - 1 : 0);
    p.pred_embd     = file.get_u32(kPredEmbd, 0);
    p.pred_hidden   = file.get_u32(kPredHidden, 0);
    p.pred_layers   = file.get_u32(kPredLayers, 0);
    p.joint_dim     = file.get_u32(kJointDim, 0);
    p.max_symbols   = file.get_u32(kMaxSymbols, 10);
    p.n_prompts     = file.get_u32(kPrompts, 0);

    // the one hparam spelled differently in the two formats
    const bool streaming = file.format() == Format::GGUF
        ? file.get_bool(kCache, false)
        : file.get_str(kAttStyle, "") == "chunked_limited";

    if (!streaming) {
        throw std::runtime_error("nemotron-asr: expected a cache-aware (streaming) checkpoint");
    }
    if (p.sample_rate == 0 || p.n_mels == 0 || p.subsampling == 0 || p.hop_length == 0) {
        throw std::runtime_error("nemotron-asr: invalid audio hparams");
    }
    return p;
}

// Variants of the architecture this code does not implement. Each would load
// without error and compute garbage, so refuse them here.
void check_supported(const ModelLoader & file, const Params & p) {
    auto refuse = [&](const std::string & why) {
        throw std::runtime_error("nemotron-asr: " + file.path() + ": " + why);
    };
    if (file.format() != Format::GGUF) {
        refuse("weights load from GGUF only for now (use NVIDIA's .gguf)");
    }
    // NeMo-Speech.cpp can store encoder Q8_0 tensors in a "planar" layout for its CUDA
    // kernels: same type tag, different bytes. Only ggml's own block layout works here.
    for (const Key & key : {kQ8Layout, kQkvQ8Layout}) {
        const std::string layout = file.get_str(key, "block_q8_0");
        if (layout != "block_q8_0") refuse(std::string(key.gguf) + " = " + layout + "; convert with --q8-layout block");
    }
    if (file.get_bool(kUseBias, false)) refuse("encoder linear biases (use_bias) are not supported");
    if (file.get_str(kConvNorm, "layer_norm") != "layer_norm") refuse("only conv_norm = layer_norm is supported");
    if (p.subsampling == 0 || (p.subsampling & (p.subsampling - 1)) != 0) refuse("subsampling must be a power of 2");

    const std::pair<const char *, uint32_t> needed[] = {
        {"asr.preprocessor.n_fft", p.n_fft},          {"asr.encoder.n_heads", p.n_head},
        {"asr.encoder.d_ff", p.n_ff},                 {"asr.encoder.conv_kernel_size", p.conv_kernel},
        {"asr.encoder.subsampling_conv_channels", p.sub_channels},
        {"asr.encoder.pos_emb_max_len", p.pos_emb_max}, {"asr.rnnt.pred_embed_dim", p.pred_embd},
        {"asr.rnnt.pred_hidden", p.pred_hidden},      {"asr.rnnt.pred_num_layers", p.pred_layers},
        {"asr.rnnt.joint_dim", p.joint_dim},
    };
    for (const auto & [key, value] : needed) {
        if (value == 0) refuse(std::string("missing hparam ") + key);
    }
    if (p.n_embd % p.n_head != 0) refuse("d_model is not a multiple of n_heads");
}

// Everything the runners share: hparams, weights, filterbank, vocab.
void load_weights(const ModelLoader & file, ggml_backend_dev_t device, Shared & s,
                  std::unique_ptr<Weights> & weights) {
    check_supported(file, s.p);

    s.vocab = file.get_str_array(kTokVocab);
    if (s.vocab.size() + 1 != s.p.vocab_size || s.p.blank_id != s.vocab.size()) {
        throw std::runtime_error("nemotron-asr: tokenizer has " + std::to_string(s.vocab.size()) +
                                 " pieces, expected vocab_size - 1 = " + std::to_string(s.p.vocab_size - 1) +
                                 " with blank last");
    }
    if (s.p.n_prompts > 0) {
        s.prompts = file.get_str_array(kPromptDict);
    }

    WeightLoader ld(file, device);
    s.mel_fb = ld.read_host("preprocessor.fb", {s.p.n_fft / 2 + 1, s.p.n_mels});
    s.enc    = EncoderWeights::declare(ld, s.p);
    s.dec    = DecoderWeights::declare(ld, s.p);
    weights  = ld.load();
}

//
// stage runner
//

// Each item is one PCM chunk of one stream; item.slot picks that stream's caches.
// Output: the text decoded from that chunk.
class AsrModelRunner : public ModelRunner {
public:
    explicit AsrModelRunner(const Shared & s) : encoder_(s), decoder_(s) {}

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
    NemotronAsr(const ModelLoader & file, ggml_backend_dev_t device) : n_tensors_(file.tensors().size()) {
        s_.p = load_params(file);
        if (device) {
            load_weights(file, device, s_, weights_);
        }
    }

    const char * arch() const override { return "nemotron-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = std::to_string(p.n_layer) + " layers, d_model " + std::to_string(p.n_embd) +
               ", vocab " + std::to_string(p.vocab_size) +
               ", chunk " + std::to_string(p.chunk_frames()) + " mel frames (" +
               std::to_string(p.chunk_samples()) + " samples), " +
               std::to_string(p.n_prompts) + " language prompts, " +
               std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " +
                   ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        SchedulerParams asr; // units: PCM samples in, text bytes out
        asr.chunk = s_.p.chunk_samples();
        // TODO: the first chunk is 1 + subsampling * right_context mel frames;
        // needs first_chunk support in SessionScheduler
        return {{
            {"asr", SchedulerKind::Session, asr, ""},
        }};
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "asr") return std::make_unique<AsrModelRunner>(s_);
        throw std::invalid_argument("nemotron-asr has no stage " + stage.name);
    }

private:
    Shared                   s_;        // the runners hold references: the model outlives them
    std::unique_ptr<Weights> weights_;  // null when loaded without weights
    size_t                   n_tensors_;
};

} // namespace
} // namespace nemotron_asr

std::unique_ptr<Model> load_nemotron_asr(const ModelLoader & file, ggml_backend_dev_t device) {
    return nemotron_asr::matches(file) ? std::make_unique<nemotron_asr::NemotronAsr>(file, device) : nullptr;
}

} // namespace vwedjat
