// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from Hugging Face transformers (Apache-2.0):
// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
//
// Modified for vwedjat.
//
// Parakeet TDT 0.6B: offline FastConformer encoder + TDT (token-and-duration transducer) head.
//
// Pipeline:  features [simple] -> encoder [simple] -> decoder [simple]
//            PCM -> normalized mel frames -> Encoder (whole utterances of similar length,
//            a batch padded to its longest) -> Decoder (TDT greedy) -> text
//            The three stages run on their own threads: the mel front end and the token
//            search run on a CPU while the encoder's next batch is on the device.
//
// Checkpoints, both in https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3:
//   - GGUF: parakeet-tdt-0.6b-v3.q8_0.gguf, tensors named after the NeMo modules
//   - safetensors: model.safetensors + config.json, processor_config.json and tokenizer.json
//     as transformers' ParakeetForTDT writes them; tensors renamed to the NeMo names below
//     (kHfNames)
// Neither format needs to store the positional encoding or the mel filterbank: both are
// computed here, as transformers does.

#include "models/parakeet_tdt_asr_offline/parakeet_tdt_asr_offline.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/mel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace vwedjat {
namespace parakeet_tdt_asr_offline {
namespace {

//
// hparams
//

//                      GGUF                                        safetensors (transformers)
const Key kArch        {"general.architecture",                     "model_type"};
const Key kHead        {"asr.head_type",                            nullptr};
const Key kSampleRate  {"asr.preprocessor.sample_rate",             "processor_config.json:feature_extractor.sampling_rate"};
const Key kMels        {"asr.preprocessor.features",                "processor_config.json:feature_extractor.feature_size"};
const Key kFft         {"asr.preprocessor.n_fft",                   "processor_config.json:feature_extractor.n_fft"};
const Key kWinSize     {"asr.preprocessor.window_size",             nullptr}; // seconds
const Key kWinStride   {"asr.preprocessor.window_stride",           nullptr}; // seconds
const Key kWinLength   {nullptr,                                    "processor_config.json:feature_extractor.win_length"}; // samples
const Key kHopLength   {nullptr,                                    "processor_config.json:feature_extractor.hop_length"}; // samples
const Key kPreemph     {"asr.preprocessor.preemph",                 "processor_config.json:feature_extractor.preemphasis"};
const Key kNormalize   {"asr.preprocessor.normalize",               nullptr}; // transformers: per feature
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
const Key kConvNorm    {"asr.encoder.conv_norm",                    nullptr}; // transformers: BatchNorm
const Key kConvCtx     {"asr.encoder.conv_context",                 nullptr};
const Key kAttStyle    {"asr.encoder.att_context_style",            nullptr};
const Key kQ8Layout    {"asr.encoder.q8_layout",                    nullptr};
const Key kQkvQ8Layout {"asr.encoder.qkv_q8_layout",                nullptr};
const Key kCache       {"asr.encoder.cache_supported",              nullptr};
const Key kEncType     {nullptr,                                    "encoder_config.model_type"};
const Key kVocab       {"asr.rnnt.vocab_size",                      "vocab_size"};
const Key kBlank       {"asr.rnnt.blank_id",                        "blank_token_id"};
const Key kPredEmbd    {"asr.rnnt.pred_embed_dim",                  "decoder_hidden_size"};
const Key kPredHidden  {"asr.rnnt.pred_hidden",                     "decoder_hidden_size"};
const Key kPredLayers  {"asr.rnnt.pred_num_layers",                 "num_decoder_layers"};
const Key kJointDim    {"asr.rnnt.joint_dim",                       "decoder_hidden_size"};
const Key kJointAct    {nullptr,                                    "hidden_act"};
const Key kMaxSymbols  {"asr.rnnt.max_symbols_per_step",            "max_symbols_per_step"};
const Key kPrompts     {"asr.rnnt.num_prompts",                     nullptr};
const Key kDurations   {"asr.tdt.durations",                        "durations"};
const Key kTokVocab    {"asr.tokenizer.vocab",                      "tokenizer.json:model.vocab"};

const std::vector<ModelLoader::NameRule> kHfNames = {
    {R"(^encoder\.subsampling\.layers\.(\d+)\.)",              "encoder.pre_encode.conv.$1."},
    {R"(^encoder\.subsampling\.linear\.)",                    "encoder.pre_encode.out."},
    {R"(\.self_attn\.([qkv])_proj\.)",                         ".self_attn.linear_$1."},
    {R"(\.self_attn\.o_proj\.)",                               ".self_attn.linear_out."},
    {R"(\.self_attn\.relative_k_proj\.)",                      ".self_attn.linear_pos."},
    {R"(\.self_attn\.bias_([uv])$)",                            ".self_attn.pos_bias_$1"},
    {R"(\.conv\.norm\.)",                                      ".conv.batch_norm."},
    {R"(^decoder\.embedding\.)",                               "decoder.prediction.embed."},
    {R"(^decoder\.lstm\.(weight|bias)_(ih|hh)_l(\d+)$)",        "decoder.prediction.dec_rnn.lstm.$2_l$3.$1"},
    {R"(^decoder\.decoder_projector\.)",                       "joint.pred."},
    {R"(^encoder_projector\.)",                                 "joint.enc."},
    {R"(^joint\.head\.)",                                       "joint.joint_net.2."},
};

bool matches(const ModelLoader & ml) {
    if (ml.format() == Format::GGUF) {
        return ml.get_str(kArch, "") == "asr" && ml.get_str(kHead, "") == "tdt";
    }
    return ml.get_str(kArch, "") == "parakeet_tdt";
}

std::string name(const ModelLoader & ml, const Key & key) {
    const char * own = ml.format() == Format::GGUF ? key.gguf : key.hf;
    return own ? own : "?";
}

// What the pipeline needs. The hparams that only shape the weights are optional
// here (0 when absent) and checked by load_weights().
Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate   = ml.get_u32(kSampleRate);
    p.n_mels        = ml.get_u32(kMels);
    p.n_fft         = ml.get_u32(kFft, 0);
    // GGUF gives the windows in seconds, transformers in samples
    if (ml.format() == Format::GGUF) {
        p.hop_length = uint32_t(std::lround(ml.get_f32(kWinStride, 0.01f) * float(p.sample_rate)));
        p.win_length = uint32_t(std::lround(ml.get_f32(kWinSize, 0.025f) * float(p.sample_rate)));
    } else {
        p.hop_length = ml.get_u32(kHopLength);
        p.win_length = ml.get_u32(kWinLength);
    }
    p.preemph        = ml.get_f32(kPreemph, 0.0f);
    p.log_zero_guard = ml.get_f32(kLogGuard, 1.0f / 16777216.0f); // NeMo's default, 2^-24
    p.hann_periodic  = ml.get_bool(kHannPeriod, false);

    p.n_layer       = ml.get_u32(kLayers);
    p.n_embd        = ml.get_u32(kEmbd);
    p.n_head        = ml.get_u32(kHeads, 0);
    p.n_ff          = ml.get_u32(kFf, 0);
    p.conv_kernel   = ml.get_u32(kConvKernel, 0);
    p.subsampling   = ml.get_u32(kSubsampling);
    p.sub_channels  = ml.get_u32(kSubChannels, 0);
    p.pos_emb_max   = ml.get_u32(kPosEmbMax, 0);
    p.xscaling      = ml.get_bool(kXScaling, true);

    p.vocab_size    = ml.get_u32(kVocab);
    p.blank_id      = ml.get_u32(kBlank, p.vocab_size > 0 ? p.vocab_size - 1 : 0);
    p.pred_embd     = ml.get_u32(kPredEmbd, 0);
    p.pred_hidden   = ml.get_u32(kPredHidden, 0);
    p.pred_layers   = ml.get_u32(kPredLayers, 0);
    p.joint_dim     = ml.get_u32(kJointDim, 0);
    p.max_symbols   = ml.get_u32(kMaxSymbols, 10);
    for (const int64_t d : ml.get_int_array(kDurations)) {
        if (d < 0 || d > 1000) {
            throw std::runtime_error("parakeet-tdt-asr-offline: " + ml.path() + ": " + name(ml, kDurations) + " has a duration of " +
                                     std::to_string(d) + " frames");
        }
        p.durations.push_back(int32_t(d));
    }

    if (p.sample_rate == 0 || p.n_mels == 0 || p.subsampling == 0 || p.hop_length == 0) {
        throw std::runtime_error("parakeet-tdt-asr-offline: " + ml.path() + ": sample rate " + std::to_string(p.sample_rate) +
                                 ", " + std::to_string(p.n_mels) + " mel bins, subsampling " + std::to_string(p.subsampling) +
                                 ", hop " + std::to_string(p.hop_length) + " samples: none may be 0");
    }
    return p;
}

// Variants of the architecture this code does not implement. Each would load
// without error and compute garbage, so refuse them here.
void check_supported(const ModelLoader & ml, const Params & p) {
    auto refuse = [&](const std::string & why) {
        throw std::runtime_error("parakeet-tdt-asr-offline: " + ml.path() + ": " + why);
    };
    // A converter can store encoder Q8_0 tensors in a "planar" layout for custom CUDA
    // kernels: same type tag, different bytes. Only ggml's own block layout works here.
    for (const Key & key : {kQ8Layout, kQkvQ8Layout}) {
        const std::string layout = ml.get_str(key, "block_q8_0");
        if (layout != "block_q8_0") refuse(std::string(key.gguf) + " = " + layout + "; convert with --q8-layout block");
    }
    // the encoder sees the whole utterance: full attention, convolutions centered on a frame
    if (ml.get_bool(kCache, false)) refuse(name(ml, kCache) + " = true: a cache-aware (streaming) encoder is not supported");
    if (ml.get_str(kAttStyle, "regular") != "regular") refuse("only att_context_style = regular is supported");
    if (ml.get_str(kEncType, "parakeet_encoder") != "parakeet_encoder") refuse(name(ml, kEncType) + " is not parakeet_encoder");
    const std::string conv_ctx = ml.get_str(kConvCtx, "symmetric");
    if (conv_ctx != "symmetric" && conv_ctx != "None") refuse("only conv_context = symmetric is supported");
    if (ml.get_str(kConvNorm, "batch_norm") != "batch_norm") refuse("only conv_norm = batch_norm is supported");
    if (ml.get_str(kNormalize, "per_feature") != "per_feature") refuse("only normalize = per_feature is supported");
    if (ml.get_bool(kUseBias, false) || ml.get_bool(kConvBias, false)) refuse("encoder linear and conv biases are not supported");
    if (ml.get_str(kAct, "silu") != "silu") refuse("only the silu feed-forward activation is supported");
    if (ml.get_str(kJointAct, "relu") != "relu") refuse("only the relu joint activation is supported");
    if (ml.get_u32(kKvHeads, p.n_head) != p.n_head) refuse("grouped K/V heads are not supported");
    if (ml.get_u32(kSubKernel, 3) != 3 || ml.get_u32(kSubStride, 2) != 2) refuse("subsampling convs must be 3x3, stride 2");
    if (ml.get_u32(kPrompts, 0) != 0) refuse("language prompts are not supported");
    if (p.subsampling == 0 || (p.subsampling & (p.subsampling - 1)) != 0) refuse("subsampling must be a power of 2");
    if (p.durations.empty()) refuse(name(ml, kDurations) + " is empty");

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
    if (p.conv_kernel % 2 != 1) refuse(name(ml, kConvKernel) + " = " + std::to_string(p.conv_kernel) + " is not odd");
}

// Everything the runners share: hparams, weights, filterbank, vocab.
void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    check_supported(ml, s.p);

    ml.rename(Format::Safetensors, kHfNames);

    s.vocab = ml.get_str_array(kTokVocab);
    if (s.vocab.size() + 1 != s.p.vocab_size || s.p.blank_id != s.vocab.size()) {
        throw std::runtime_error("parakeet-tdt-asr-offline: " + ml.path() + ": tokenizer has " + std::to_string(s.vocab.size()) +
                                 " pieces, expected vocab_size - 1 = " + std::to_string(s.p.vocab_size - 1) +
                                 " with blank last");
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

void normalize_per_feature(std::vector<float> & mel, int64_t n_mels) {
    const int64_t n = int64_t(mel.size()) / n_mels;
    if (n < 2 || int64_t(mel.size()) != n * n_mels) {
        throw std::logic_error("normalize_per_feature: " + std::to_string(mel.size()) + " floats are not 2 or more frames of " +
                               std::to_string(n_mels));
    }
    for (int64_t m = 0; m < n_mels; ++m) {
        double sum = 0.0;
        for (int64_t t = 0; t < n; ++t) sum += mel[size_t(t * n_mels + m)];
        const double mean = sum / double(n);
        double sq = 0.0;
        for (int64_t t = 0; t < n; ++t) {
            const double x = mel[size_t(t * n_mels + m)] - mean;
            sq += x * x;
        }
        const double scale = 1.0 / (std::sqrt(sq / double(n - 1)) + 1e-5);
        for (int64_t t = 0; t < n; ++t) mel[size_t(t * n_mels + m)] = float((mel[size_t(t * n_mels + m)] - mean) * scale);
    }
}

Features::Features(const Shared & s)
    : p_(s.p),
      log_mel_({s.p.n_fft, s.p.hop_length, s.p.win_length, s.p.n_mels, s.p.preemph, s.p.log_zero_guard, s.p.hann_periodic},
               s.mel_fb) {}

int64_t Features::compute(const std::vector<float> & pcm, std::vector<float> & mel) const {
    mel.clear();
    // The centered STFT gives one more frame, which starts past the last whole hop: the
    // reference leaves it out of an utterance's length.
    const int64_t n = int64_t(pcm.size() / p_.hop_length);
    if (n < 2) return 0;
    log_mel_.compute(pcm.data(), pcm.size(), /*pad_left =*/ true, mel);
    mel.resize(size_t(n) * p_.n_mels);
    normalize_per_feature(mel, p_.n_mels);
    return n;
}

namespace {

//
// stage runners
//

// Stage "features". Each item is the whole PCM of one request (the stage's input is
// closed). Output: its normalized mel frames as features; none for less than two frames.
class ParakeetTdtFeaturesModelRunner : public ModelRunner {
public:
    explicit ParakeetTdtFeaturesModelRunner(const Shared & s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        features_ = std::make_unique<Features>(s);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!features_) throw std::runtime_error("parakeet-tdt-asr-offline: the model was loaded without weights");
        metrics::Span span("features");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload mel;
            features_->compute(inputs[i].pcm, mel.features);
            out.push_back({batch.items[i].id, std::move(mel), true});
        }
        return out;
    }

private:
    std::unique_ptr<Features> features_;
};

// Stage "encoder". Each item is the mel frames of one request; output: its encoder
// frames (joint_dim floats each) as features.
class ParakeetTdtEncoderModelRunner : public ModelRunner {
public:
    explicit ParakeetTdtEncoderModelRunner(const Shared & s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_      = std::make_unique<GraphRunner>(s.device);
        encoder_ = std::make_unique<Encoder>(s, *gr_);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) throw std::runtime_error("parakeet-tdt-asr-offline: the model was loaded without weights");
        const size_t n = batch.items.size();
        // The attention is quadratic in the length: the server splits long uploads into chunks
        // (pipeline_config().audio_chunking), so a request is at most max_audio_clip_s long.
        std::vector<const std::vector<float> *> mel;
        std::vector<size_t> items;
        for (size_t i = 0; i < n; ++i) {
            if (inputs[i].features.empty()) continue; // too short for a frame: no text
            mel.push_back(&inputs[i].features);
            items.push_back(i);
        }
        if (!mel.empty()) encoder_->forward(mel, enc_);
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < n; ++i) out.push_back({batch.items[i].id, {}, true});
        for (size_t g = 0; g < items.size(); ++g) out[items[g]].data.features = std::move(enc_[g]);
        return out;
    }

private:
    std::unique_ptr<GraphRunner>    gr_;
    std::unique_ptr<Encoder>        encoder_;
    std::vector<std::vector<float>> enc_;
};

// Stage "decoder". Each item is the encoder frames of one request; output: its text.
class ParakeetTdtDecoderModelRunner : public ModelRunner {
public:
    explicit ParakeetTdtDecoderModelRunner(const Shared & s) : s_(s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        // one thread: the graphs are a few small products, and a second full pool would
        // take the CPUs from the encoder's while both stages run
        gr_      = std::make_unique<GraphRunner>(s.device, 1);
        decoder_ = std::make_unique<Decoder>(s, *gr_);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!decoder_) throw std::runtime_error("parakeet-tdt-asr-offline: the model was loaded without weights");
        const size_t n = batch.items.size(), J = s_.p.joint_dim;
        std::vector<const float *> enc;
        std::vector<int> frames;
        for (size_t i = 0; i < n; ++i) {
            if (inputs[i].features.size() % J != 0) {
                throw std::logic_error("parakeet-tdt-asr-offline: " + std::to_string(inputs[i].features.size()) +
                                       " encoder floats, not frames of " + std::to_string(J));
            }
            enc.push_back(inputs[i].features.data());
            frames.push_back(int(inputs[i].features.size() / J));
        }
        const std::vector<std::vector<int32_t>> tokens = decoder_->greedy(enc, frames);
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < n; ++i) {
            StagePayload text;
            text.text = decoder_->detokenize(tokens[i]);
            out.push_back({batch.items[i].id, std::move(text), true});
        }
        return out;
    }

private:
    const Shared &               s_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Decoder>     decoder_;
};

//
// schedulers
//

// features: the front end takes its requests one by one, so SimpleScheduler's budget suits it
class ParakeetTdtFeaturesSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "parakeet_tdt_features_simple_scheduler"; }
};

// Before its first frame an encoder call takes about as long as this many more encoder
// frames (7 ms, and 0.11 ms a frame in a batch: Q8 weights on an RTX 3060).
constexpr int64_t kCallFrames = 60;

// encoder: whole requests of similar length. A call computes the batch padded to its
// longest request, so a short request next to a long one is mostly padding (56% of the
// frames of 200 LibriSpeech files batched as they came). The batch is the oldest waiting
// request, which is never passed over, with the requests next to it in length that give
// the most real units for the time the call takes: its cost before the first frame
// (`call_units`) plus the padded units. The padded size stays within max_batch_units; a
// longer request runs alone.
class ParakeetTdtEncoderSimpleScheduler : public SimpleScheduler {
public:
    ParakeetTdtEncoderSimpleScheduler(const SchedulerParams & params, int64_t call_units)
        : SimpleScheduler(params), call_units_(call_units) {}
    const char * name() const override { return "parakeet_tdt_encoder_simple_scheduler"; }

protected:
    void arrange(std::vector<const Request *> & ready) const override {
        const Request * oldest = ready.front();
        std::stable_sort(ready.begin(), ready.end(), [](const Request * a, const Request * b) { return a->n_pending < b->n_pending; });
        const size_t n = ready.size(), at = size_t(std::find(ready.begin(), ready.end(), oldest) - ready.begin());
        std::vector<int64_t> sum(n + 1, 0); // units of the first i requests by length
        for (size_t i = 0; i < n; ++i) sum[i + 1] = sum[i] + ready[i]->n_pending;

        // every run of neighbours in length that holds the oldest request
        const size_t most = size_t(params().max_batch_size);
        size_t best_lo = at, best_hi = at;
        double best    = -1.0;
        for (size_t lo = at + 1 > most ? at + 1 - most : 0; lo <= at; ++lo) {
            for (size_t hi = at; hi < n && hi - lo < most; ++hi) {
                const int64_t padded = ready[hi]->n_pending * int64_t(hi - lo + 1);
                if (padded > params().max_batch_units && hi > lo) break;
                const double rate = double(sum[hi + 1] - sum[lo]) / double(call_units_ + padded);
                if (rate > best) {
                    best    = rate;
                    best_lo = lo;
                    best_hi = hi;
                }
            }
        }
        ready.erase(ready.begin() + std::ptrdiff_t(best_hi) + 1, ready.end());
        ready.erase(ready.begin(), ready.begin() + std::ptrdiff_t(best_lo));
    }

    // the padded size, which arrange() keeps within max_batch_units
    bool fits(const ScheduleBatch & batch, const Request & /*r*/, int64_t n) const override {
        int64_t longest = n;
        for (const BatchItem & item : batch.items) longest = std::max(longest, item.n_units);
        return longest * int64_t(batch.items.size() + 1) <= params().max_batch_units;
    }

private:
    const int64_t call_units_;
};

// decoder: the search takes its frames unpadded, so SimpleScheduler's budget suits it
class ParakeetTdtDecoderSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "parakeet_tdt_decoder_simple_scheduler"; }
};

//
// model
//

class ParakeetTdt : public Model {
public:
    ParakeetTdt(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        load(ml, device, s_, weights_);
    }

    const char * arch() const override { return "parakeet-tdt-asr-offline"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }
    // whole utterances only: under realtime a speaker would see no text before the commit
    ModelCapabilities capabilities() const override { return {true, false, false}; } // transcription, realtime, speech

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = std::to_string(p.n_layer) + " layers, d_model " + std::to_string(p.n_embd) + ", vocab " +
                          std::to_string(p.vocab_size) + ", " + std::to_string(p.durations.size()) +
                          " durations, whole utterance, " + std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        const Params & p = s_.p;
        // a request is at most 30 s of audio when the server splits uploads (audio_chunking)
        const int64_t mel_s = int64_t(p.sample_rate / p.hop_length) * p.n_mels; // floats of mel frames a second
        const int64_t enc_s = int64_t(p.sample_rate / p.hop_length) * p.joint_dim / p.subsampling; // of encoder frames
        SchedulerParams features; // units: PCM samples
        features.max_batch_units = int64_t(features.max_batch_size) * 30 * p.sample_rate;
        SchedulerParams encoder;  // units: floats of mel frames
        encoder.max_batch_units = 240 * mel_s; // padded audio per batch (the encoder's scheduler); a longer request runs alone
        SchedulerParams decoder;  // units: floats of encoder frames
        // the search costs little per utterance: every request that waits shares its graphs
        decoder.max_batch_size  = 64;
        decoder.max_batch_units = int64_t(decoder.max_batch_size) * 30 * enc_s;
        PipelineConfig config{{
            {"features", SchedulerKind::Simple, features, "encoder"},
            {"encoder",  SchedulerKind::Simple, encoder,  "decoder"},
            {"decoder",  SchedulerKind::Simple, decoder,  ""},
        }};
        // Long uploads in chunks of up to 30 s (the default), cut at quiet points: a chunk is
        // one more utterance.
        config.audio_chunking.enabled = true;
        return config;
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "features") return std::make_unique<ParakeetTdtFeaturesSimpleScheduler>(stage.params);
        if (stage.name == "encoder") {
            // the encoder's units are floats of mel frames
            return std::make_unique<ParakeetTdtEncoderSimpleScheduler>(stage.params, kCallFrames * s_.p.subsampling * s_.p.n_mels);
        }
        if (stage.name == "decoder")  return std::make_unique<ParakeetTdtDecoderSimpleScheduler>(stage.params);
        throw std::invalid_argument("parakeet-tdt-asr-offline has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "features") return std::make_unique<ParakeetTdtFeaturesModelRunner>(s_);
        if (stage.name == "encoder")  return std::make_unique<ParakeetTdtEncoderModelRunner>(s_);
        if (stage.name == "decoder")  return std::make_unique<ParakeetTdtDecoderModelRunner>(s_);
        throw std::invalid_argument("parakeet-tdt-asr-offline has no stage " + stage.name);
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

} // namespace parakeet_tdt_asr_offline

std::unique_ptr<Model> load_parakeet_tdt_asr_offline(ModelLoader & ml, ggml_backend_dev_t device) {
    return parakeet_tdt_asr_offline::matches(ml) ? std::make_unique<parakeet_tdt_asr_offline::ParakeetTdt>(ml, device) : nullptr;
}

} // namespace vwedjat
