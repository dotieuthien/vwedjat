// Nemotron 3.5 ASR Streaming 0.6B: cache-aware FastConformer encoder + RNNT head.
//
// Pipeline:  features [session] -> encoder [streaming_simple] -> decoder [streaming_simple]
//            PCM chunk -> mel frames -> Encoder (cache per slot) -> Decoder (RNNT greedy) -> text
//
// Checkpoints, both in https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b:
//   - GGUF: nemotron-3.5-asr-streaming-0.6b.q8_0.gguf, tensors named after the NeMo modules
//   - safetensors: model.safetensors + config.json, processor_config.json and tokenizer.json
//     as transformers' Nemotron3_5AsrForRNNT writes them; tensors renamed to the NeMo
//     names below (kHfNames)
// Neither format needs to store the positional encoding or the mel filterbank: both are
// computed here, as transformers does.

#include "models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/mel.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace vwedjat {
namespace nemotron_3_5_asr_streaming {
namespace {

//
// hparams
//

//                      GGUF                                        safetensors (transformers)
const Key kArch        {"general.architecture",                     "model_type"};
const Key kHead        {"asr.head_type",                            nullptr};
const Key kEncType     {nullptr,                                    "encoder_config.model_type"};
const Key kSampleRate  {"asr.preprocessor.sample_rate",             "processor_config.json:feature_extractor.sampling_rate"};
const Key kMels        {"asr.preprocessor.features",                "processor_config.json:feature_extractor.feature_size"};
const Key kFft         {"asr.preprocessor.n_fft",                   "processor_config.json:feature_extractor.n_fft"};
const Key kWinSize     {"asr.preprocessor.window_size",             nullptr}; // seconds
const Key kWinStride   {"asr.preprocessor.window_stride",           nullptr}; // seconds
const Key kWinLength   {nullptr,                                    "processor_config.json:feature_extractor.win_length"}; // samples
const Key kHopLength   {nullptr,                                    "processor_config.json:feature_extractor.hop_length"}; // samples
const Key kPreemph     {"asr.preprocessor.preemph",                 "processor_config.json:feature_extractor.preemphasis"};
const Key kDither      {"asr.preprocessor.dither",                  nullptr};
const Key kLogGuard    {"asr.preprocessor.log_zero_guard_value",    nullptr}; // transformers: 2^-24, the default
const Key kHannPeriod  {"asr.preprocessor.hann_periodic",           nullptr}; // transformers: false, the default
const Key kLayers      {"asr.encoder.n_layers",                     "encoder_config.num_hidden_layers"};
const Key kEmbd        {"asr.encoder.d_model",                      "encoder_config.hidden_size"};
const Key kHeads       {"asr.encoder.n_heads",                      "encoder_config.num_attention_heads"};
const Key kKvHeads     {nullptr,                                    "encoder_config.num_key_value_heads"};
const Key kFf          {"asr.encoder.d_ff",                         "encoder_config.intermediate_size"};
const Key kAct         {nullptr,                                    "encoder_config.hidden_act"};
const Key kConvKernel  {"asr.encoder.conv_kernel_size",             "encoder_config.conv_kernel_size"};
const Key kSubsampling {"asr.encoder.subsampling_factor",           "encoder_config.subsampling_factor"};
const Key kSubChannels {"asr.encoder.subsampling_conv_channels",    "encoder_config.subsampling_conv_channels"};
const Key kSubKernel   {nullptr,                                    "encoder_config.subsampling_conv_kernel_size"};
const Key kSubStride   {nullptr,                                    "encoder_config.subsampling_conv_stride"};
const Key kPosEmbMax   {"asr.encoder.pos_emb_max_len",              "encoder_config.max_position_embeddings"};
const Key kUseBias     {"asr.encoder.use_bias",                     "encoder_config.attention_bias"};
const Key kConvBias    {nullptr,                                    "encoder_config.convolution_bias"};
const Key kXScaling    {"asr.encoder.xscaling",                     "encoder_config.scale_input"};
const Key kConvNorm    {"asr.encoder.conv_norm",                    nullptr}; // transformers: LayerNorm
const Key kConvCtx     {"asr.encoder.conv_context",                 nullptr};
const Key kQ8Layout    {"asr.encoder.q8_layout",                    nullptr};
const Key kQkvQ8Layout {"asr.encoder.qkv_q8_layout",                nullptr};
const Key kCache       {"asr.encoder.cache_supported",              nullptr};
const Key kLeftCtx     {"asr.encoder.train_left_ctx",               nullptr};
const Key kWindow      {nullptr,                                    "encoder_config.sliding_window"}; // left context + 1
const Key kRightCtx    {"asr.encoder.train_right_ctx",              "encoder_config.default_num_lookahead_tokens"};
const Key kVocab       {"asr.rnnt.vocab_size",                      "vocab_size"};
const Key kBlank       {"asr.rnnt.blank_id",                        "blank_token_id"};
const Key kPredEmbd    {"asr.rnnt.pred_embed_dim",                  "decoder_hidden_size"};
const Key kPredHidden  {"asr.rnnt.pred_hidden",                     "decoder_hidden_size"};
const Key kPredLayers  {"asr.rnnt.pred_num_layers",                 "num_decoder_layers"};
const Key kJointDim    {"asr.rnnt.joint_dim",                       "decoder_hidden_size"};
const Key kJointAct    {nullptr,                                    "hidden_act"};
const Key kMaxSymbols  {"asr.rnnt.max_symbols_per_step",            "max_symbols_per_step"};
const Key kPrompts     {"asr.rnnt.num_prompts",                     "num_prompts"};
const Key kPromptDict  {"asr.rnnt.prompt_dictionary",               "processor_config.json:prompt_dictionary"};
const Key kTokVocab    {"asr.tokenizer.vocab",                      "tokenizer.json:model.vocab"};

const std::vector<ModelLoader::NameRule> kHfNames = {
    {R"(^encoder\.subsampling\.conv_in\.)",                  "encoder.pre_encode.conv.0."},
    {R"(^encoder\.subsampling\.layers\.0\.depthwise_conv\.)", "encoder.pre_encode.conv.2."},
    {R"(^encoder\.subsampling\.layers\.0\.pointwise_conv\.)", "encoder.pre_encode.conv.3."},
    {R"(^encoder\.subsampling\.layers\.1\.depthwise_conv\.)", "encoder.pre_encode.conv.5."},
    {R"(^encoder\.subsampling\.layers\.1\.pointwise_conv\.)", "encoder.pre_encode.conv.6."},
    {R"(^encoder\.subsampling\.linear\.)",                   "encoder.pre_encode.out."},
    {R"(\.self_attn\.([qkv])_proj\.)",                        ".self_attn.linear_$1."},
    {R"(\.self_attn\.o_proj\.)",                              ".self_attn.linear_out."},
    {R"(\.self_attn\.relative_k_proj\.)",                     ".self_attn.linear_pos."},
    {R"(\.self_attn\.bias_([uv])$)",                           ".self_attn.pos_bias_$1"},
    {R"(\.conv\.norm\.)",                                     ".conv.batch_norm."},
    {R"(^decoder\.embedding\.)",                              "decoder.prediction.embed."},
    {R"(^decoder\.lstm\.(weight|bias)_(ih|hh)_l(\d+)$)",       "decoder.prediction.dec_rnn.lstm.$2_l$3.$1"},
    {R"(^decoder\.decoder_projector\.)",                      "joint.pred."},
    {R"(^encoder_projector\.)",                                "joint.enc."},
    {R"(^joint\.head\.)",                                      "joint.joint_net.2."},
    {R"(^prompt_projector\.linear_1\.)",                       "prompt_kernel.0."},
    {R"(^prompt_projector\.linear_2\.)",                       "prompt_kernel.2."},
};

bool matches(const ModelLoader & ml) {
    if (ml.format() == Format::GGUF) {
        return ml.get_str(kArch, "") == "asr" && ml.get_str(kHead, "") == "rnnt";
    }
    return ml.get_str(kArch, "") == "nemotron3_5_asr";
}

// What the pipeline needs. The hparams that only shape the weights are optional
// here (0 when absent) and checked by load_weights().
// The key as the checkpoint's format spells it; `other` is the key of the format that names it differently
std::string name(const ModelLoader & ml, const Key & key, const Key & other) {
    const bool gguf = ml.format() == Format::GGUF;
    const char * own = gguf ? key.gguf : key.hf, * alt = gguf ? other.gguf : other.hf;
    return own ? own : alt ? alt : "?";
}
std::string name(const ModelLoader & ml, const Key & key) { return name(ml, key, key); }

Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate   = ml.get_u32(kSampleRate);
    p.n_mels        = ml.get_u32(kMels);
    p.n_fft         = ml.get_u32(kFft, 0);
    // the hparams the two formats spell differently: GGUF gives the windows in seconds and
    // the left context; transformers gives samples and the attention window (left + 1)
    if (ml.format() == Format::GGUF) {
        p.hop_length   = uint32_t(std::lround(ml.get_f32(kWinStride, 0.01f) * float(p.sample_rate)));
        p.win_length   = uint32_t(std::lround(ml.get_f32(kWinSize, 0.025f) * float(p.sample_rate)));
        p.left_context = ml.get_u32(kLeftCtx, 0);
    } else {
        p.hop_length   = ml.get_u32(kHopLength);
        p.win_length   = ml.get_u32(kWinLength);
        p.left_context = ml.get_u32(kWindow, 1) - 1;
    }
    p.preemph       = ml.get_f32(kPreemph, 0.0f);
    p.dither        = ml.get_f32(kDither, 0.0f);
    p.log_zero_guard = ml.get_f32(kLogGuard, 1.0f / 16777216.0f); // NeMo's default, 2^-24
    p.hann_periodic = ml.get_bool(kHannPeriod, false);

    p.n_layer       = ml.get_u32(kLayers);
    p.n_embd        = ml.get_u32(kEmbd);
    p.n_head        = ml.get_u32(kHeads, 0);
    p.n_ff          = ml.get_u32(kFf, 0);
    p.conv_kernel   = ml.get_u32(kConvKernel, 0);
    p.subsampling   = ml.get_u32(kSubsampling);
    p.sub_channels  = ml.get_u32(kSubChannels, 0);
    p.pos_emb_max   = ml.get_u32(kPosEmbMax, 0);
    p.right_context = ml.get_u32(kRightCtx, 0);
    p.xscaling      = ml.get_bool(kXScaling, true);

    p.vocab_size    = ml.get_u32(kVocab);
    p.blank_id      = ml.get_u32(kBlank, p.vocab_size > 0 ? p.vocab_size - 1 : 0);
    p.pred_embd     = ml.get_u32(kPredEmbd, 0);
    p.pred_hidden   = ml.get_u32(kPredHidden, 0);
    p.pred_layers   = ml.get_u32(kPredLayers, 0);
    p.joint_dim     = ml.get_u32(kJointDim, 0);
    p.max_symbols   = ml.get_u32(kMaxSymbols, 10);
    p.n_prompts     = ml.get_u32(kPrompts, 0);

    const bool streaming = ml.format() == Format::GGUF
        ? ml.get_bool(kCache, false)
        : ml.get_str(kEncType, "") == "nemotron_asr_streaming_encoder";

    if (!streaming) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: " + ml.path() + ": " + name(ml, kCache, kEncType) +
                                 " does not say a cache-aware (streaming) encoder");
    }
    if (p.sample_rate == 0 || p.n_mels == 0 || p.subsampling == 0 || p.hop_length == 0) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: " + ml.path() + ": sample rate " + std::to_string(p.sample_rate) +
                                 ", " + std::to_string(p.n_mels) + " mel bins, subsampling " + std::to_string(p.subsampling) +
                                 ", hop " + std::to_string(p.hop_length) + " samples: none may be 0");
    }
    return p;
}

// Variants of the architecture this code does not implement. Each would load
// without error and compute garbage, so refuse them here.
void check_supported(const ModelLoader & ml, const Params & p) {
    auto refuse = [&](const std::string & why) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: " + ml.path() + ": " + why);
    };
    // A converter can store encoder Q8_0 tensors in a "planar" layout for custom CUDA
    // kernels: same type tag, different bytes. Only ggml's own block layout works here.
    for (const Key & key : {kQ8Layout, kQkvQ8Layout}) {
        const std::string layout = ml.get_str(key, "block_q8_0");
        if (layout != "block_q8_0") refuse(std::string(key.gguf) + " = " + layout + "; convert with --q8-layout block");
    }
    if (ml.get_bool(kUseBias, false) || ml.get_bool(kConvBias, false)) refuse("encoder linear and conv biases are not supported");
    if (ml.get_str(kAct, "silu") != "silu") refuse("only the silu feed-forward activation is supported");
    if (ml.get_str(kJointAct, "relu") != "relu") refuse("only the relu joint activation is supported");
    if (ml.get_u32(kKvHeads, p.n_head) != p.n_head) refuse("grouped K/V heads are not supported");
    if (ml.get_u32(kSubKernel, 3) != 3 || ml.get_u32(kSubStride, 2) != 2) refuse("subsampling convs must be 3x3, stride 2");
    if (ml.get_str(kConvNorm, "layer_norm") != "layer_norm") refuse("only conv_norm = layer_norm is supported");
    if (ml.get_str(kConvCtx, "causal") != "causal") refuse("only conv_context = causal is supported");
    if (p.subsampling == 0 || (p.subsampling & (p.subsampling - 1)) != 0) refuse("subsampling must be a power of 2");
    // zero frames in front of a stream stand for the padding of its first chunk: they must
    // come out as the frames every chunk drops
    if (p.chunk_mel() - p.first_chunk_mel() != int64_t(p.drop_extra) * p.subsampling) {
        refuse("first chunk of " + std::to_string(p.first_chunk_mel()) + " mel frames and later ones of " +
               std::to_string(p.chunk_mel()) + ": expected " + std::to_string(p.drop_extra * p.subsampling) +
               " apart (drop_extra * subsampling)");
    }
    // the attention cache is a ring of whole chunks
    if (p.left_context % p.chunk_enc() != 0) {
        refuse("left context of " + std::to_string(p.left_context) + " frames is not a multiple of the chunk's " +
               std::to_string(p.chunk_enc()));
    }

    const std::pair<const Key *, uint32_t> needed[] = {
        {&kFft, p.n_fft},               {&kHeads, p.n_head},           {&kFf, p.n_ff},
        {&kConvKernel, p.conv_kernel},  {&kSubChannels, p.sub_channels}, {&kPosEmbMax, p.pos_emb_max},
        {&kPredEmbd, p.pred_embd},      {&kPredHidden, p.pred_hidden}, {&kPredLayers, p.pred_layers},
        {&kJointDim, p.joint_dim},
    };
    for (const auto & [key, value] : needed) {
        if (value == 0) refuse("missing hparam " + name(ml, *key));
    }
    if (p.n_embd % p.n_head != 0) {
        refuse(name(ml, kEmbd) + " = " + std::to_string(p.n_embd) + " is not a multiple of " + name(ml, kHeads) + " = " +
               std::to_string(p.n_head));
    }
    // the cache-aware encoder attends over a left context, with relative positions the table must hold
    if (p.left_context == 0) refuse(name(ml, kLeftCtx, kWindow) + " gives no left context");
    const uint64_t window = uint64_t(p.left_context) + uint64_t(p.chunk_enc());
    if (window > p.pos_emb_max) {
        refuse("attention window of " + std::to_string(window) + " frames, " + name(ml, kPosEmbMax) + " = " +
               std::to_string(p.pos_emb_max));
    }
}

// Everything the runners share: hparams, weights, filterbank, vocab, prompts.
void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s,
                  std::unique_ptr<Weights> & weights) {
    check_supported(ml, s.p);

    ml.rename(Format::Safetensors, kHfNames);

    s.vocab = ml.get_str_array(kTokVocab);
    if (s.vocab.size() + 1 != s.p.vocab_size || s.p.blank_id != s.vocab.size()) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: " + ml.path() + ": tokenizer has " + std::to_string(s.vocab.size()) +
                                 " pieces, expected vocab_size - 1 = " + std::to_string(s.p.vocab_size - 1) +
                                 " with blank last");
    }
    // language -> prompt id, with aliases ("en-US" and "en" are both 0, "auto" is 101)
    if (s.p.n_prompts > 0) {
        for (const auto & [lang, id] : ml.get_str_int_map(kPromptDict)) {
            if (id < 0 || uint64_t(id) >= s.p.n_prompts) {
                throw std::runtime_error("nemotron-3.5-asr-streaming: " + ml.path() + ": prompt '" + lang + "' has id " +
                                         std::to_string(id) + ", expected < " + std::to_string(s.p.n_prompts));
            }
            s.prompt_ids[lang] = int32_t(id);
        }
    }

    // computed, as transformers' feature extractor does; NVIDIA's GGUF also stores it
    s.mel_fb = layers::mel_filter_bank(s.p.n_fft / 2 + 1, s.p.n_mels, 0.0, s.p.sample_rate / 2.0, s.p.sample_rate,
                                       layers::MelNorm::Slaney, layers::MelScale::Slaney);
    ml.ignore_prefix("preprocessor.fb");
    s.enc    = EncoderWeights::declare(ml, s.p);
    s.dec    = DecoderWeights::declare(ml, s.p);
    weights  = ml.load(device);
    s.device = device;
}

} // namespace

void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.p = load_params(ml);
    if (device) load_weights(ml, device, s, weights);
}

namespace {

//
// stage runners
//
// features -> encoder -> decoder, a thread each: the mel front end and the token search
// run on a CPU while the encoder's next batch is on the device. item.slot picks a
// stream's state in each of them.

// A stream runs on the input it has, at most `chunk` units a step. `chunk` is what one
// encoder call takes of a stream, so a stream with more waiting (an uploaded file) moves
// that much a step and a live stream what it has. No stage waits for a round number of
// units: an encoder chunk is complete (first_chunk_mel() - 1) * hop_length + n_fft / 2
// samples into a stream and every chunk_samples() from there, so a front end that waited
// for whole chunks of samples would hold each chunk back by the rest of one. Once the input
// is consumed, one Decode item flushes the stream. A batch is bounded by max_batch_size
// alone: a stream costs one item whatever its step holds.
class NemotronFeaturesSessionScheduler : public SessionScheduler {
public:
    using SessionScheduler::SessionScheduler;
    const char * name() const override { return "nemotron_features_session_scheduler"; }

protected:
    bool    decodes() const override { return true; }
    int64_t step_units(const Request & r) const override { return std::min(params().chunk, r.n_pending); }
    bool    fits(const ScheduleBatch &, const Request &, int64_t) const override { return true; }
};

// The rounds of the encoder and the decoder. A round is what a stream that arrives
// meanwhile waits for, and what the streams in it wait for before their output moves on,
// so a round is kept to about one call: the streams with at most a chunk waiting (live
// streams) all run and come first, and the others (uploaded files) share `round` chunks,
// the same power of two each and at most `chunk` units of a stream, on whole chunks so
// that they fill one call. What a file does not get stays with the scheduler for the next
// round. A stream's chunk k is complete at first + k * step units.
class ChunkRounds {
public:
    ChunkRounds(int64_t first, int64_t step, int64_t round) : first_(first), step_(step), round_(round) {}

    // chunks complete in what waits, past those that ran
    int64_t waiting(const Request & r) const {
        return r.phase == Phase::Decode ? 0 : chunks(r.n_past + r.n_pending) - chunks(r.n_past);
    }

    // at most a chunk first, then longest wait first; never-run streams have last_step = -1
    bool before(const Request & a, const Request & b) const {
        if ((waiting(a) > 1) != (waiting(b) > 1)) return waiting(b) > 1;
        return a.last_step < b.last_step;
    }

    void plan(const std::vector<const Request *> & ready, const SchedulerParams & params) {
        units_.clear();
        const size_t n = std::min(ready.size(), size_t(params.max_batch_size));
        int64_t files = 0;
        for (size_t i = 0; i < n; ++i) files += waiting(*ready[i]) > 1;
        int64_t share = params.chunk / step_;
        if (files > 0) {
            while (share > 1 && share * files > round_) share /= 2;
            files = std::min(files, std::max<int64_t>(round_, 1)); // more files than chunks: the longest waiting
        }
        for (size_t i = 0; i < n; ++i) {
            const Request & r = *ready[i];
            const int64_t   w = waiting(r);
            if (r.phase == Phase::Decode) {
                units_[r.id] = 1;
            } else if (w <= 1) {
                units_[r.id] = r.n_pending;
            } else if (files-- > 0) {
                // all of it, or up to the end of chunk done + share - 1
                units_[r.id] = w <= share ? r.n_pending : first_ + (chunks(r.n_past) + share - 1) * step_ - r.n_past;
            }
        }
    }

    // 0 for a request this step left out (a file past the round's): fits() then refuses it
    int64_t units(const Request & r) const {
        const auto it = units_.find(r.id);
        return it == units_.end() ? 0 : it->second;
    }
    bool planned(const Request & r) const { return units_.count(r.id) != 0; }

private:
    int64_t chunks(int64_t units) const { return units >= first_ ? (units - first_) / step_ + 1 : 0; }

    const int64_t                first_, step_, round_;
    std::map<RequestId, int64_t> units_; // this step's
};

// The encoder's: mel frames in, `chunk` the frames of the most chunks one call takes.
class NemotronEncoderStreamingSimpleScheduler : public StreamingSimpleScheduler {
public:
    NemotronEncoderStreamingSimpleScheduler(const SchedulerParams & params, ChunkRounds rounds)
        : StreamingSimpleScheduler(params), rounds_(std::move(rounds)) {}
    const char * name() const override { return "nemotron_encoder_streaming_simple_scheduler"; }

protected:
    bool    decodes() const override { return true; }
    bool    before(const Request & a, const Request & b) const override { return rounds_.before(a, b); }
    void    plan(const std::vector<const Request *> & ready) override { rounds_.plan(ready, params()); }
    int64_t step_units(const Request & r) const override { return rounds_.units(r); }
    bool    fits(const ScheduleBatch &, const Request & r, int64_t) const override { return rounds_.planned(r); }

private:
    ChunkRounds rounds_;
};

// The decoder's: encoder frames in, the same rounds.
class NemotronDecoderStreamingSimpleScheduler : public StreamingSimpleScheduler {
public:
    NemotronDecoderStreamingSimpleScheduler(const SchedulerParams & params, ChunkRounds rounds)
        : StreamingSimpleScheduler(params), rounds_(std::move(rounds)) {}
    const char * name() const override { return "nemotron_decoder_streaming_simple_scheduler"; }

protected:
    bool    decodes() const override { return true; }
    bool    before(const Request & a, const Request & b) const override { return rounds_.before(a, b); }
    void    plan(const std::vector<const Request *> & ready) override { rounds_.plan(ready, params()); }
    int64_t step_units(const Request & r) const override { return rounds_.units(r); }
    bool    fits(const ScheduleBatch &, const Request & r, int64_t) const override { return rounds_.planned(r); }

private:
    ChunkRounds rounds_;
};

// PCM in, mel frames out: only the frames whose window lies on real samples. The first
// frames see n_fft / 2 zeros in front, as torch.stft(center=True).
class NemotronFeaturesModelRunner : public ModelRunner {
public:
    NemotronFeaturesModelRunner(const Shared & s, const SchedulerParams & params)
        : s_(s), streams_(size_t(params.max_slots)) {
        if (!s.device) return; // loaded without weights: run_batch fails
        features_ = std::make_unique<Features>(s);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!features_) throw std::runtime_error("nemotron-3.5-asr-streaming: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            Stream & st = streams_.at(size_t(item.slot));
            if (slots_.is_new(item.slot, item.id)) st = Stream{};
            StagePayload mel;
            if (item.phase == Phase::Prefill) feed(st, inputs[i].pcm, mel.features);
            out.push_back({item.id, std::move(mel), item.phase == Phase::Decode});
        }
        return out;
    }

private:
    struct Stream {
        std::vector<float> audio;          // samples the front end still needs
        int64_t            audio_base = 0; // stream index of audio[0]
        int64_t            n_mel = 0;      // mel frames produced so far
    };

    void feed(Stream & st, const std::vector<float> & pcm, std::vector<float> & mel) {
        const Params & p = s_.p;
        const int64_t half = p.n_fft / 2, hop = p.hop_length;
        st.audio.insert(st.audio.end(), pcm.begin(), pcm.end());

        const int64_t end   = st.audio_base + int64_t(st.audio.size());
        const int64_t i_max = end >= half ? (end - half) / hop + 1 : 0;
        if (i_max > st.n_mel) {
            metrics::Span span("features");
            std::vector<float> frames;
            int64_t first_frame = 0;
            if (st.n_mel * hop < half) {
                features_->compute(st.audio.data(), st.audio.size(), /*pad_left =*/ true, frames);
            } else {
                const int64_t off = st.n_mel * hop - half - st.audio_base;
                features_->compute(st.audio.data() + off, st.audio.size() - size_t(off), /*pad_left =*/ false, frames);
                first_frame = st.n_mel;
            }
            const int64_t skip = st.n_mel - first_frame;
            const int64_t take = std::min<int64_t>(int64_t(frames.size() / p.n_mels) - skip, i_max - st.n_mel);
            if (take > 0) {
                mel.insert(mel.end(), frames.begin() + skip * p.n_mels, frames.begin() + (skip + take) * p.n_mels);
                st.n_mel += take;
            }
        }

        // keep the left context of the next frame
        const int64_t keep = std::max<int64_t>(0, st.n_mel * hop - half);
        if (keep > st.audio_base) {
            st.audio.erase(st.audio.begin(), st.audio.begin() + (keep - st.audio_base));
            st.audio_base = keep;
        }
    }

    const Shared &            s_;
    std::unique_ptr<Features> features_;
    SlotRequests              slots_;
    std::vector<Stream>       streams_;
};

// An encoder call reads every weight once, however many chunks it encodes. A stream with
// several chunks waiting (an uploaded file, a live stream that fell behind) gives a call up
// to kMaxChunks of them, and a call holds kCallChunks for all its streams: its graph's
// memory grows with them. Before its first chunk a call takes about as long as kCallCost
// more chunks (9 ms and 1.4 ms a chunk with float weights on an RTX 3060).
constexpr int kMaxChunks = 32, kCallChunks = 128, kCallCost = 6;

// Chunks of files a round encodes, and chunks of a stream a round decodes: the decoder
// takes a chunk of every stream at a time, so its rounds cost by their longest item.
constexpr int kRoundChunks = 32, kDecodeChunks = 8;

// Mel frames in, joint-projected encoder frames out. The encoder consumes mel frames in
// NeMo's cache-aware geometry: chunk_mel() frames that overlap the previous chunk by
// pre_encode_cache. A stream's first chunk has first_chunk_mel() frames; zero frames in
// front make it as long as the others, so that it shares their calls.
class NemotronEncoderModelRunner : public ModelRunner {
public:
    NemotronEncoderModelRunner(const Shared & s, const SchedulerParams & params) : s_(s), streams_(size_t(params.max_slots)) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_      = std::make_unique<GraphRunner>(s.device);
        encoder_ = std::make_unique<Encoder>(s, *gr_, params.max_slots, params.max_batch_size);

        // TODO: the language from the request ("language" param) once stages see request params
        const auto it = s.prompt_ids.find("auto");
        prompt_ = it == s.prompt_ids.end() ? -1 : it->second;
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) throw std::runtime_error("nemotron-3.5-asr-streaming: the model was loaded without weights");

        const size_t n = batch.items.size();
        std::vector<Stream *> streams(n);
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < n; ++i) {
            const BatchItem & item = batch.items[i];
            Stream & st = streams_.at(size_t(item.slot));
            if (slots_.is_new(item.slot, item.id)) {
                st = Stream{};
                st.mel.assign(size_t(s_.p.first_pad()) * s_.p.n_mels, 0.0f);
                encoder_->reset_slot(item.slot);
            }
            streams[i] = &st;
            if (item.phase == Phase::Decode) { // input closed and consumed
                pad_end(st);
            } else {
                st.mel.insert(st.mel.end(), inputs[i].features.begin(), inputs[i].features.end());
            }
            out.push_back({item.id, {}, item.phase == Phase::Decode});
        }

        // Each round, the call that encodes the most chunks for the time it takes. A call
        // takes the same number of chunks from each of its streams. A stream at its end can
        // have fewer: zero frames fill it up, which changes nothing before them (a chunk sees
        // only what came earlier), and its caches are not read again. Streams share powers of
        // two, so that the shapes in use stay few; a stream alone gives all it has.
        const Params & p    = s_.p;
        const size_t   step = size_t(p.chunk_enc()) * p.joint_dim;
        std::vector<int>    ready(n);
        std::vector<size_t> pick, best, ending;
        for (;;) {
            ending.clear();
            for (size_t i = 0; i < n; ++i) {
                const int64_t frames = int64_t(streams[i]->mel.size() / p.n_mels);
                ready[i] = frames >= p.chunk_mel() ? int((frames - p.chunk_mel()) / p.chunk_frames()) + 1 : 0;
                if (batch.items[i].phase == Phase::Decode && ready[i] > 0) ending.push_back(i);
            }
            std::stable_sort(ending.begin(), ending.end(), [&](size_t a, size_t b) { return ready[a] > ready[b]; });

            int    best_chunks = 0, best_real = 0;
            double best_rate   = 0;
            for (int chunks = 1; chunks <= kMaxChunks; ++chunks) {
                const size_t limit = (chunks & (chunks - 1)) == 0 ? size_t(kCallChunks / chunks) : 1;
                auto rate = [&](int real, size_t streams_in) { return double(real) / double(kCallCost + chunks * int(streams_in)); };
                pick.clear();
                int real = 0;
                for (size_t i = 0; i < n && pick.size() < limit; ++i) {
                    if (ready[i] < chunks) continue;
                    pick.push_back(i);
                    real += chunks;
                }
                for (const size_t i : ending) { // the longest first, while they earn their place
                    if (pick.size() >= limit) break;
                    if (ready[i] >= chunks) continue;
                    if (!pick.empty() && rate(real + ready[i], pick.size() + 1) <= rate(real, pick.size())) break;
                    pick.push_back(i);
                    real += ready[i];
                }
                if (pick.empty()) continue;
                const double r = rate(real, pick.size());
                if (r > best_rate || (r == best_rate && real > best_real)) {
                    best_rate   = r;
                    best_real   = real;
                    best_chunks = chunks;
                    best        = pick;
                }
            }
            if (best_chunks == 0) break;

            group_.clear();
            const size_t call_frames = size_t(p.chunk_mel() + (best_chunks - 1) * p.chunk_frames());
            for (const size_t i : best) {
                Stream & st = *streams[i];
                if (st.mel.size() < call_frames * p.n_mels) st.mel.resize(call_frames * p.n_mels, 0.0f);
                group_.push_back({batch.items[i].slot, st.mel.data(), st.cache_filled, prompt_, st.first});
            }
            encoder_->forward(group_, enc_, best_chunks);
            for (size_t g = 0; g < best.size(); ++g) {
                Stream & st = *streams[best[g]];
                const size_t chunks = size_t(std::min(ready[best[g]], best_chunks)); // the rest was the fill
                std::vector<float> & dst = out[best[g]].data.features;
                const auto from = enc_.begin() + std::ptrdiff_t(g * step * size_t(best_chunks));
                dst.insert(dst.end(), from, from + std::ptrdiff_t(chunks * step));
                st.first        = false;
                st.cache_filled = int(std::min(st.cache_filled + int64_t(best_chunks) * p.chunk_enc(), int64_t(p.left_context)));
                if (int(chunks) < best_chunks) st.mel.clear(); // at its end
                else st.mel.erase(st.mel.begin(), st.mel.begin() + std::ptrdiff_t(chunks) * p.chunk_frames() * p.n_mels);
            }
        }
        return out;
    }

private:
    struct Stream {
        std::vector<float> mel;              // mel frames not consumed yet, n_mels each
        bool               first = true;     // the next chunk is the stream's first: mel starts with first_pad() zero frames
        int                cache_filled = 0; // encoder frames in the attention cache
    };

    // End of stream: zero mel frames let the last real frames see their full right
    // context, and give the predictor a silent frame to emit pending tokens.
    void pad_end(Stream & st) {
        const Params & p = s_.p;
        if (st.first && st.mel.size() <= size_t(p.first_pad()) * p.n_mels) { // no audio came
            st.mel.clear();
            return;
        }
        st.mel.resize(st.mel.size() + size_t(p.chunk_mel() + p.chunk_frames()) * p.n_mels, 0.0f);
    }

    const Shared &               s_;
    SlotRequests                 slots_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Encoder>     encoder_;
    std::vector<Stream>          streams_;
    std::vector<EncoderInput>    group_; // the encoder batch being built
    std::vector<float>           enc_;   // its encoder output
    int                          prompt_ = -1;
};

// Encoder frames in, text out: chunk_enc() frames of every stream per decoding pass.
class NemotronDecoderModelRunner : public ModelRunner {
public:
    NemotronDecoderModelRunner(const Shared & s, const SchedulerParams & params) : s_(s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        // one thread: the graphs are a few small products, and a second full pool would
        // take the CPUs from the encoder's while both stages run
        gr_      = std::make_unique<GraphRunner>(s.device, 1);
        decoder_ = std::make_unique<Decoder>(s, *gr_, params.max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!decoder_) throw std::runtime_error("nemotron-3.5-asr-streaming: the model was loaded without weights");

        const size_t n    = batch.items.size();
        const int    T    = int(s_.p.chunk_enc());
        const size_t step = size_t(T) * s_.p.joint_dim;
        std::vector<std::vector<int32_t>> tokens(n);
        size_t rounds = 0;
        for (size_t i = 0; i < n; ++i) {
            const BatchItem & item = batch.items[i];
            if (size_t(item.slot) >= chunks_.size()) chunks_.resize(size_t(item.slot) + 1, 0);
            if (slots_.is_new(item.slot, item.id)) {
                decoder_->reset_slot(item.slot);
                chunks_[size_t(item.slot)] = 0;
            }
            if (inputs[i].features.size() % step != 0) {
                throw std::logic_error("nemotron-3.5-asr-streaming: the decoder got " + std::to_string(inputs[i].features.size()) +
                                       " floats, not whole chunks of " + std::to_string(step));
            }
            rounds = std::max(rounds, inputs[i].features.size() / step);
        }
        for (size_t r = 0; r < rounds; ++r) {
            frames_.clear();
            items_.clear();
            for (size_t i = 0; i < n; ++i) {
                if (inputs[i].features.size() / step <= r) continue;
                frames_.push_back({batch.items[i].slot, inputs[i].features.data() + r * step});
                items_.push_back(i);
            }
            const auto shown = decoder_->greedy(frames_, T);
            for (size_t g = 0; g < items_.size(); ++g) {
                tokens[items_[g]].insert(tokens[items_[g]].end(), shown[g].begin(), shown[g].end());
            }
        }

        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < n; ++i) {
            const BatchItem & item = batch.items[i];
            StagePayload text;
            text.text = decoder_->detokenize(item.slot, tokens[i]);
            int64_t & chunks = chunks_[size_t(item.slot)];
            chunks += int64_t(inputs[i].features.size() / step);
            out.push_back({item.id, std::move(text), item.phase == Phase::Decode, audio_done(chunks)});
        }
        return out;
    }

private:
    // Samples of a stream that are decoded once `chunks` encoder chunks of it are: those the
    // front end needed for the last mel frame of chunk `chunks - 1`. The frames a chunk
    // re-reads from the one before (pre_encode_cache) count once, and the zero frames at
    // either end of a stream are no audio: the Coordinator never counts past what it received.
    int64_t audio_done(int64_t chunks) const {
        const Params & p = s_.p;
        if (chunks <= 0) return 0;
        return (p.first_chunk_mel() - 1 + (chunks - 1) * p.chunk_frames()) * int64_t(p.hop_length) + p.n_fft / 2;
    }

    const Shared &               s_;
    SlotRequests                 slots_;
    std::vector<int64_t>         chunks_; // per slot: encoder chunks of its stream decoded so far
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Decoder>     decoder_;
    std::vector<DecoderInput>    frames_; // the decoding pass being built
    std::vector<size_t>          items_;  // its batch items
};

//
// model
//

class Nemotron : public Model {
public:
    Nemotron(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        load(ml, device, s_, weights_);
    }

    const char * arch() const override { return "nemotron-3.5-asr-streaming"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }
    ModelCapabilities capabilities() const override { return {true, true, false}; } // transcription, realtime, speech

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
        const Params & p = s_.p;
        SchedulerParams features, encoder, decoder; // units: PCM samples, floats of mel frames, floats of encoder frames
        // a step takes what a stream has waiting, up to the chunks one encoder call takes
        features.chunk = kMaxChunks * p.chunk_samples();
        encoder.chunk  = kMaxChunks * p.chunk_frames() * p.n_mels;  // the runner regroups frames into the encoder's chunks
        decoder.chunk  = kDecodeChunks * p.chunk_enc() * p.joint_dim;
        return {{
            {"features", SchedulerKind::Session,         features, "encoder"},
            {"encoder",  SchedulerKind::StreamingSimple, encoder,  "decoder"},
            {"decoder",  SchedulerKind::StreamingSimple, decoder,  ""},
        }};
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        const Params & p = s_.p;
        if (stage.name == "features") return std::make_unique<NemotronFeaturesSessionScheduler>(stage.params);
        if (stage.name == "encoder") {
            return std::make_unique<NemotronEncoderStreamingSimpleScheduler>(
                stage.params, ChunkRounds(p.first_chunk_mel() * p.n_mels, p.chunk_frames() * p.n_mels, kRoundChunks));
        }
        if (stage.name == "decoder") {
            const int64_t step = p.chunk_enc() * p.joint_dim;
            return std::make_unique<NemotronDecoderStreamingSimpleScheduler>(
                stage.params, ChunkRounds(step, step, stage.params.max_batch_size * int64_t(kDecodeChunks)));
        }
        throw std::invalid_argument("nemotron-3.5-asr-streaming has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "features") return std::make_unique<NemotronFeaturesModelRunner>(s_, stage.params);
        if (stage.name == "encoder")  return std::make_unique<NemotronEncoderModelRunner>(s_, stage.params);
        if (stage.name == "decoder")  return std::make_unique<NemotronDecoderModelRunner>(s_, stage.params);
        throw std::invalid_argument("nemotron-3.5-asr-streaming has no stage " + stage.name);
    }

private:
    Shared                   s_;        // the runners hold references: the model outlives them
    std::unique_ptr<Weights> weights_;  // null when loaded without weights
    size_t                   n_tensors_;
};

} // namespace

const std::vector<ModelLoader::NameRule> & hf_tensor_names() {
    return kHfNames;
}

} // namespace nemotron_3_5_asr_streaming

std::unique_ptr<Model> load_nemotron_3_5_asr_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    return nemotron_3_5_asr_streaming::matches(ml) ? std::make_unique<nemotron_3_5_asr_streaming::Nemotron>(ml, device) : nullptr;
}

} // namespace vwedjat
