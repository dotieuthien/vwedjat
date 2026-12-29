// SPDX-License-Identifier: Apache-2.0
//
// Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0 and -nano): speech recognition of
// whole utterances in 14 languages, with punctuation. A conformer encoder with rotary
// positions, and an autoregressive Transformer decoder that attends to its frames.
//
// Loads the safetensors folder of the Hugging Face repo (transformers'
// CohereAsrV2ForConditionalGeneration; the tensors keep their NeMo names there), or the GGUF
// that tools/convert/cohere_transcribe_to_gguf.py makes of it: the same tensor names, and the
// keys below. The GGUFs made for other runtimes use other schemas and do not load.
//
// Pipeline:  features [simple] -> encoder [simple] -> decoder [omni]
//   features  PCM of a request -> log-mel frames, normalized per mel bin (CPU)
//   encoder   mel frames -> encoder frames as the decoder attends to them; requests of
//             similar length share a call, padded to the longest
//   decoder   encoder frames -> text: a greedy search, a token a step of every request
//             that is being transcribed; a request joins at any step and leaves at its end
// Each stage has its own thread, so the front end and the search run while the encoder's
// next batch is on the device.
//
// The server splits long uploads into chunks (audio_chunking), which the model sees as
// utterances of their own.
// TODO: the language and the transcript mode from the request; the prompt asks the model
// to detect the language and to transcribe verbatim.
// TODO: word timestamps (the checkpoint's aux_ctc heads).

#include "models/cohere_transcribe_2_asr_offline/cohere_transcribe_2_asr_offline.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/mel.hpp"
#include "scheduling/padded_batch.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace vwedjat {
namespace cohere_transcribe_2_asr_offline {
namespace {

//
// hparams: the keys of our GGUF, which the converter writes, and config.json and its
// neighbours in the model folder
//

const Key kArch         {"general.architecture",                                     "model_type"};
const Key kSampleRate   {"cohere-transcribe-2.features.sampling_rate",               "processor_config.json:feature_extractor.sampling_rate"};
const Key kMels         {"cohere-transcribe-2.features.feature_size",                "processor_config.json:feature_extractor.feature_size"};
const Key kFft          {"cohere-transcribe-2.features.n_fft",                       "processor_config.json:feature_extractor.n_fft"};
const Key kWinLength    {"cohere-transcribe-2.features.win_length",                  "processor_config.json:feature_extractor.win_length"};
const Key kHopLength    {"cohere-transcribe-2.features.hop_length",                  "processor_config.json:feature_extractor.hop_length"};
const Key kPreemph      {"cohere-transcribe-2.features.preemphasis",                 "processor_config.json:feature_extractor.preemphasis"};
const Key kMaxClip      {"cohere-transcribe-2.features.max_audio_clip_s",            "processor_config.json:feature_extractor.max_audio_clip_s"};
const Key kLayers       {"cohere-transcribe-2.encoder.num_hidden_layers",            "encoder_config.num_hidden_layers"};
const Key kEmbd         {"cohere-transcribe-2.encoder.hidden_size",                  "encoder_config.hidden_size"};
const Key kHeads        {"cohere-transcribe-2.encoder.num_attention_heads",          "encoder_config.num_attention_heads"};
const Key kFf           {"cohere-transcribe-2.encoder.intermediate_size",            "encoder_config.intermediate_size"};
const Key kAct          {"cohere-transcribe-2.encoder.hidden_act",                   "encoder_config.hidden_act"};
const Key kSubAct       {"cohere-transcribe-2.encoder.subsampling_act",              "encoder_config.subsampling_act"};
const Key kConvKernel   {"cohere-transcribe-2.encoder.conv_kernel_size",             "encoder_config.conv_kernel_size"};
const Key kSubsampling  {"cohere-transcribe-2.encoder.subsampling_factor",           "encoder_config.subsampling_factor"};
const Key kSubChannels  {"cohere-transcribe-2.encoder.subsampling_conv_channels",    "encoder_config.subsampling_conv_channels"};
const Key kSubKernel    {"cohere-transcribe-2.encoder.subsampling_conv_kernel_size", "encoder_config.subsampling_conv_kernel_size"};
const Key kSubStride    {"cohere-transcribe-2.encoder.subsampling_conv_stride",      "encoder_config.subsampling_conv_stride"};
const Key kEncMels      {"cohere-transcribe-2.encoder.num_mel_bins",                 "encoder_config.num_mel_bins"};
const Key kAttBias      {"cohere-transcribe-2.encoder.attention_bias",               "encoder_config.attention_bias"};
const Key kOutBias      {"cohere-transcribe-2.encoder.attention_output_bias",        "encoder_config.attention_output_bias"};
const Key kMlpBias      {"cohere-transcribe-2.encoder.mlp_bias",                     "encoder_config.mlp_bias"};
const Key kConvBias     {"cohere-transcribe-2.encoder.convolution_bias",             "encoder_config.convolution_bias"};
const Key kQkNorm       {"cohere-transcribe-2.encoder.qk_norm",                      "encoder_config.qk_norm"};
const Key kFfScale      {"cohere-transcribe-2.encoder.feed_forward_residual_scale",  "encoder_config.feed_forward_residual_scale"};
const Key kRmsEps       {"cohere-transcribe-2.encoder.rms_norm_eps",                 "encoder_config.rms_norm_eps"};
const Key kRopeType     {"cohere-transcribe-2.encoder.rope_type",                    "encoder_config.rope_parameters.rope_type"};
const Key kRopeTheta    {"cohere-transcribe-2.encoder.rope_theta",                   "encoder_config.rope_parameters.rope_theta"};
const Key kVocab        {"cohere-transcribe-2.decoder.vocab_size",                   "decoder_config.vocab_size"};
const Key kDecLayers    {"cohere-transcribe-2.decoder.num_hidden_layers",            "decoder_config.num_hidden_layers"};
const Key kDecEmbd      {"cohere-transcribe-2.decoder.hidden_size",                  "decoder_config.hidden_size"};
const Key kDecHeads     {"cohere-transcribe-2.decoder.num_attention_heads",          "decoder_config.num_attention_heads"};
const Key kDecKvHeads   {"cohere-transcribe-2.decoder.num_key_value_heads",          "decoder_config.num_key_value_heads"};
const Key kDecHeadDim   {"cohere-transcribe-2.decoder.head_dim",                     "decoder_config.head_dim"};
const Key kDecFf        {"cohere-transcribe-2.decoder.intermediate_size",            "decoder_config.intermediate_size"};
const Key kDecAct       {"cohere-transcribe-2.decoder.hidden_act",                   "decoder_config.hidden_act"};
const Key kDecAttBias   {"cohere-transcribe-2.decoder.attention_bias",               "decoder_config.attention_bias"};
const Key kDecMlpBias   {"cohere-transcribe-2.decoder.mlp_bias",                     "decoder_config.mlp_bias"};
const Key kDecRmsEps    {"cohere-transcribe-2.decoder.rms_norm_eps",                 "decoder_config.rms_norm_eps"};
const Key kDecRopeType  {"cohere-transcribe-2.decoder.rope_type",                    "decoder_config.rope_parameters.rope_type"};
const Key kDecRopeTheta {"cohere-transcribe-2.decoder.rope_theta",                   "decoder_config.rope_parameters.rope_theta"};
const Key kDecEncEmbd   {"cohere-transcribe-2.decoder.encoder_hidden_size",          "decoder_config.encoder_hidden_size"};
const Key kEos          {"cohere-transcribe-2.eos_token_id",                         "eos_token_id"};
const Key kStart        {"cohere-transcribe-2.decoder_start_token_id",               "decoder_start_token_id"};
const Key kTied         {"cohere-transcribe-2.tie_word_embeddings",                  "tie_word_embeddings"};
const Key kMaxLength    {"cohere-transcribe-2.generation.max_length",                "generation_config.json:max_length"};
const Key kTokVocab     {"cohere-transcribe-2.tokenizer.vocab",                      "tokenizer.json:model.vocab"};

// The decoder's prompt after its start token: the context is empty, the transcript has
// punctuation and capitals, keeps what was said as it was said, and the model names the
// language itself.
const char * const kPrompt[] = {"<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|unklang|>"};

bool matches(const ModelLoader & ml) {
    // llama.cpp's GGUFs of the model say cohere_asr_v2 too, over other keys and tensors
    return ml.get_str(kArch, "") == (ml.format() == Format::GGUF ? "cohere-transcribe-2" : "cohere_asr_v2");
}

// the key as the checkpoint at hand spells it, for messages
std::string name_in(const ModelLoader & ml, const Key & key) {
    return ml.format() == Format::GGUF ? key.gguf : key.hf;
}

// What the pipeline needs. The hparams that only shape the weights are optional
// here (0 when absent) and checked by load_weights().
Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate    = ml.get_u32(kSampleRate);
    p.n_mels         = ml.get_u32(kMels);
    p.n_fft          = ml.get_u32(kFft, 0);
    p.hop_length     = ml.get_u32(kHopLength);
    p.win_length     = ml.get_u32(kWinLength, 0);
    p.preemph        = ml.get_f32(kPreemph, 0.0f);

    p.n_layer        = ml.get_u32(kLayers);
    p.n_embd         = ml.get_u32(kEmbd);
    p.n_head         = ml.get_u32(kHeads, 0);
    p.n_ff           = ml.get_u32(kFf, 0);
    p.conv_kernel    = ml.get_u32(kConvKernel, 0);
    p.subsampling    = ml.get_u32(kSubsampling);
    p.sub_channels   = ml.get_u32(kSubChannels, 0);
    p.rope_theta     = ml.get_f32(kRopeTheta, 0.0f);
    p.rms_eps        = ml.get_f32(kRmsEps, 0.0f);
    p.max_mel_frames = uint32_t(ml.get_f32(kMaxClip, 0.0f) * float(p.sample_rate) / float(p.hop_length));

    p.vocab_size     = ml.get_u32(kVocab);
    p.dec_layer      = ml.get_u32(kDecLayers);
    p.dec_embd       = ml.get_u32(kDecEmbd);
    p.dec_head       = ml.get_u32(kDecHeads, 0);
    p.dec_kv_head    = ml.get_u32(kDecKvHeads, 0);
    p.dec_head_dim   = ml.get_u32(kDecHeadDim, 0);
    p.dec_ff         = ml.get_u32(kDecFf, 0);
    p.dec_rope_theta = ml.get_f32(kDecRopeTheta, 0.0f);
    p.dec_rms_eps    = ml.get_f32(kDecRmsEps, 0.0f);
    p.max_length     = ml.get_u32(kMaxLength, 0);
    p.eos_id         = int32_t(ml.get_u32(kEos));
    p.start_id       = int32_t(ml.get_u32(kStart));

    if (p.sample_rate == 0 || p.n_mels == 0 || p.subsampling == 0 || p.hop_length == 0 || p.dec_embd == 0) {
        throw std::runtime_error("cohere-transcribe-2-asr-offline: " + ml.path() + ": sample rate " + std::to_string(p.sample_rate) +
                                 ", " + std::to_string(p.n_mels) + " mel bins, subsampling " + std::to_string(p.subsampling) +
                                 ", hop " + std::to_string(p.hop_length) + " samples, decoder width " + std::to_string(p.dec_embd) +
                                 ": none may be 0");
    }
    return p;
}

// Variants of the architecture this code does not implement. Each would load
// without error and compute garbage, so refuse them here.
void check_supported(const ModelLoader & ml, const Params & p) {
    auto refuse = [&](const std::string & why) {
        throw std::runtime_error("cohere-transcribe-2-asr-offline: " + ml.path() + ": " + why);
    };
    if (ml.get_str(kAct, "silu") != "silu" || ml.get_str(kDecAct, "silu") != "silu") refuse("only the silu feed-forward activation is supported");
    if (ml.get_str(kSubAct, "silu") != "silu") refuse("only the silu subsampling activation is supported");
    if (ml.get_str(kRopeType, "default") != "default" || ml.get_str(kDecRopeType, "default") != "default") {
        refuse("only the default rotary positions are supported");
    }
    if (ml.get_bool(kAttBias, false) || ml.get_bool(kDecAttBias, false)) refuse("attention biases are not supported");
    if (!ml.get_bool(kOutBias, true)) refuse(name_in(ml, kOutBias) + " = false is not supported");
    if (!ml.get_bool(kMlpBias, true)) refuse(name_in(ml, kMlpBias) + " = false is not supported");
    if (ml.get_bool(kDecMlpBias, false)) refuse(name_in(ml, kDecMlpBias) + " = true is not supported");
    if (!ml.get_bool(kConvBias, true)) refuse(name_in(ml, kConvBias) + " = false is not supported");
    if (!ml.get_bool(kQkNorm, true)) refuse(name_in(ml, kQkNorm) + " = false is not supported");
    if (ml.get_f32(kFfScale, 0.5f) != 0.5f) refuse(name_in(ml, kFfScale) + " must be 0.5");
    if (!ml.get_bool(kTied, true)) refuse("an output projection of its own (tie_word_embeddings = false) is not supported");
    if (ml.get_u32(kSubKernel, 3) != 3 || ml.get_u32(kSubStride, 2) != 2) refuse("subsampling convs must be 3x3, stride 2");
    if (p.subsampling == 0 || (p.subsampling & (p.subsampling - 1)) != 0) refuse("subsampling must be a power of 2");
    if (ml.get_u32(kEncMels, p.n_mels) != p.n_mels) {
        refuse(name_in(ml, kEncMels) + " = " + std::to_string(ml.get_u32(kEncMels, 0)) + ", the feature extractor makes " +
               std::to_string(p.n_mels));
    }
    if (ml.get_u32(kDecEncEmbd, p.n_embd) != p.n_embd) {
        refuse(name_in(ml, kDecEncEmbd) + " = " + std::to_string(ml.get_u32(kDecEncEmbd, 0)) + ", the encoder's width is " +
               std::to_string(p.n_embd));
    }

    const std::pair<const Key *, uint32_t> needed[] = {
        {&kFft, p.n_fft},            {&kWinLength, p.win_length},   {&kHeads, p.n_head},          {&kFf, p.n_ff},
        {&kConvKernel, p.conv_kernel}, {&kSubChannels, p.sub_channels}, {&kDecLayers, p.dec_layer}, {&kDecHeads, p.dec_head},
        {&kDecKvHeads, p.dec_kv_head}, {&kDecHeadDim, p.dec_head_dim}, {&kDecFf, p.dec_ff},       {&kMaxLength, p.max_length},
        {&kMaxClip, p.max_mel_frames},
    };
    for (const auto & [key, value] : needed) {
        if (value == 0) refuse("missing hparam " + name_in(ml, *key));
    }
    if (p.rope_theta <= 0.0f || p.dec_rope_theta <= 0.0f || p.rms_eps <= 0.0f || p.dec_rms_eps <= 0.0f) {
        refuse("rope_theta and rms_norm_eps of the encoder and the decoder must be positive");
    }
    if (p.n_embd % p.n_head != 0 || (p.n_embd / p.n_head) % 2 != 0) {
        refuse(name_in(ml, kEmbd) + " = " + std::to_string(p.n_embd) + " does not give " + std::to_string(p.n_head) +
               " heads of an even size");
    }
    if (p.dec_head % p.dec_kv_head != 0 || p.dec_head_dim % 2 != 0) {
        refuse(std::to_string(p.dec_head) + " decoder heads of " + std::to_string(p.dec_head_dim) + " over " +
               std::to_string(p.dec_kv_head) + " key/value heads: the heads must be a multiple, their size even");
    }
    if (p.conv_kernel % 2 != 1) refuse(name_in(ml, kConvKernel) + " = " + std::to_string(p.conv_kernel) + " is not odd");
    if (p.max_length <= std::size(kPrompt) + 1) {
        refuse(name_in(ml, kMaxLength) + " = " + std::to_string(p.max_length) + " leaves no room after the prompt");
    }
}

// Everything the runners share: hparams, weights, filterbank, vocab, prompt.
void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    check_supported(ml, s.p);

    s.vocab = ml.get_str_array(kTokVocab);
    if (s.vocab.size() != s.p.vocab_size) {
        throw std::runtime_error("cohere-transcribe-2-asr-offline: " + ml.path() + ": tokenizer has " + std::to_string(s.vocab.size()) +
                                 " pieces, " + name_in(ml, kVocab) + " = " + std::to_string(s.p.vocab_size));
    }
    for (const char * piece : kPrompt) {
        const auto it = std::find(s.vocab.begin(), s.vocab.end(), piece);
        if (it == s.vocab.end()) {
            throw std::runtime_error("cohere-transcribe-2-asr-offline: " + ml.path() + ": tokenizer has no piece " + piece);
        }
        s.prompt.push_back(int32_t(it - s.vocab.begin()));
    }

    // computed, as the reference's feature extractor does; the checkpoint also stores it and its window
    s.mel_fb = layers::mel_filter_bank(s.p.n_fft / 2 + 1, s.p.n_mels, 0.0, s.p.sample_rate / 2.0, s.p.sample_rate,
                                       layers::MelNorm::Slaney, layers::MelScale::Slaney);
    ml.ignore_prefix("preprocessor.featurizer.");
    ml.ignore_prefix("aux_ctc.");                // the heads that time the words
    ml.ignore_file("fp8_scales.safetensors");    // activation scales for an FP8 runtime
    s.enc    = EncoderWeights::declare(ml, s.p);
    s.dec    = DecoderWeights::declare(ml, s.p);
    weights  = ml.load(device);
    s.enc.fold_half_steps();
    s.device = device;
}

} // namespace

void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.p = load_params(ml);
    if (device) load_weights(ml, device, s, weights);
}

Features::Features(const Shared & s)
    : p_(s.p),
      // log(mel + 2^-24) with a symmetric Hann window, as the reference's feature extractor
      log_mel_({s.p.n_fft, s.p.hop_length, s.p.win_length, s.p.n_mels, s.p.preemph, 1.0f / 16777216.0f, false}, s.mel_fb) {}

int64_t Features::compute(const std::vector<float> & pcm, std::vector<float> & mel) const {
    mel.clear();
    // The centered STFT gives one more frame, which starts past the last whole hop: the
    // reference leaves it out of an utterance's length.
    const int64_t n = int64_t(pcm.size() / p_.hop_length);
    if (n < 2) return 0;
    log_mel_.compute(pcm.data(), pcm.size(), /*pad_left =*/ true, mel);
    mel.resize(size_t(n) * p_.n_mels);
    layers::normalize_per_feature(mel, p_.n_mels);
    return n;
}

namespace {

//
// stage runners
//

// Stage "features". Each item is the whole PCM of one request; output: its mel frames
// as features, none for a request too short for two frames.
class CohereTranscribe2FeaturesModelRunner : public ModelRunner {
public:
    explicit CohereTranscribe2FeaturesModelRunner(const Shared & s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        features_ = std::make_unique<Features>(s);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!features_) throw std::runtime_error("cohere-transcribe-2-asr-offline: the model was loaded without weights");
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
// frames (dec_embd floats each) as features.
class CohereTranscribe2EncoderModelRunner : public ModelRunner {
public:
    explicit CohereTranscribe2EncoderModelRunner(const Shared & s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_      = std::make_unique<GraphRunner>(s.device);
        encoder_ = std::make_unique<Encoder>(s, *gr_);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) throw std::runtime_error("cohere-transcribe-2-asr-offline: the model was loaded without weights");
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

// Stage "decoder". A request comes with its encoder frames (a Prefill item), which the
// decoder reads with the prompt, then takes a step of the search with every other request
// that is being transcribed (Decode items) until its transcript ends: output, its text.
class CohereTranscribe2DecoderModelRunner : public ModelRunner {
public:
    CohereTranscribe2DecoderModelRunner(const Shared & s, const SchedulerParams & params) : s_(s), place_(size_t(params.max_slots), -1) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_      = std::make_unique<GraphRunner>(s.device);
        decoder_ = std::make_unique<Decoder>(s, *gr_, params.max_slots);
        for (int i = params.max_slots - 1; i >= 0; --i) free_.push_back(i);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!decoder_) throw std::runtime_error("cohere-transcribe-2-asr-offline: the model was loaded without weights");
        metrics::Span span("decoder");
        const size_t n = batch.items.size(), D = s_.p.dec_embd;
        std::vector<int>    places;
        std::vector<size_t> items;
        for (size_t i = 0; i < n; ++i) {
            const BatchItem & item = batch.items[i];
            int & place = place_[size_t(item.slot)];
            if (slots_.is_new(item.slot, item.id) && place >= 0) leave(place); // the slot's last request did not end here
            if (item.phase == Phase::Prefill) {
                const std::vector<float> & frames = inputs[i].features;
                if (frames.empty() || frames.size() % D != 0 || place >= 0) {
                    throw std::logic_error("cohere-transcribe-2-asr-offline: " + std::to_string(frames.size()) + " encoder floats for a request" +
                                           (place >= 0 ? " that has its frames" : "") + ", not once whole frames of " + std::to_string(D));
                }
                // The search computes every place up to the highest in use: a request takes the lowest free one.
                place = free_.back();
                free_.pop_back();
                if (decoder_->join(place, frames.data(), int(frames.size() / D))) leave(place); // nothing was said
            }
            if (place < 0) continue; // no frames (audio too short for one) or no token: no text
            places.push_back(place);
            items.push_back(i);
        }
        const std::vector<bool> ended = decoder_->step(places);
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < n; ++i) out.push_back({batch.items[i].id, {}, place_[size_t(batch.items[i].slot)] < 0});
        for (size_t g = 0; g < items.size(); ++g) {
            if (!ended[g]) continue;
            out[items[g]].data.text = decoder_->detokenize(decoder_->tokens(places[g]));
            out[items[g]].finished  = true;
            leave(place_[size_t(batch.items[items[g]].slot)]);
        }
        return out;
    }

private:
    // gives the place back; the caller's reference into place_ is set to -1
    void leave(int & place) {
        decoder_->leave(place);
        free_.insert(std::upper_bound(free_.begin(), free_.end(), place, std::greater<int>()), place);
        place = -1;
    }

    const Shared &               s_;
    SlotRequests                 slots_;
    std::vector<int>             place_; // by the scheduler's slot: the request's slot in the decoder, -1 without one
    std::vector<int>             free_;  // the decoder's free slots, the lowest last
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Decoder>     decoder_;
};

//
// schedulers
//

// features: the front end takes its requests one by one, so SimpleScheduler's budget suits it
class CohereTranscribe2FeaturesSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "cohere_transcribe_2_features_simple_scheduler"; }
};

// Before its first frame an encoder call takes about as long as this many more encoder
// frames. Measured on an RTX 3060 with 64 LibriSpeech requests in flight: 15 to 100 give the
// same throughput within 3%, 240 loses 10% to padding.
constexpr int64_t kCallFrames = 60;

// encoder: whole requests of similar length, a batch padded to its longest
class CohereTranscribe2EncoderSimpleScheduler : public SimpleScheduler {
public:
    // call_units: what a call costs before its first frame, in units
    CohereTranscribe2EncoderSimpleScheduler(const SchedulerParams & params, int64_t call_units)
        : SimpleScheduler(params), call_units_(call_units) {}
    const char * name() const override { return "cohere_transcribe_2_encoder_simple_scheduler"; }

protected:
    void order_tail(const Request & oldest, ReadyIterator first, ReadyIterator last) const override {
        order_by_length(oldest, first, last);
    }
    bool fits(const ScheduleBatch & batch, const Request & /*r*/, int64_t n) const override {
        return fits_padded(batch, n, params(), call_units_);
    }

private:
    const int64_t call_units_;
};

// decoder: a token of every request being transcribed, then the new requests, each with all
// its encoder frames: the runner takes them in one pass
class CohereTranscribe2DecoderOmniScheduler : public OmniScheduler {
public:
    using OmniScheduler::OmniScheduler;
    const char * name() const override { return "cohere_transcribe_2_decoder_omni_scheduler"; }

protected:
    int64_t prefill_units(const Request & r) const override { return r.n_pending; }
};

//
// model
//

class CohereTranscribe2Asr : public Model {
public:
    CohereTranscribe2Asr(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        load(ml, device, s_, weights_);
    }

    const char * arch() const override { return "cohere-transcribe-2-asr-offline"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }
    // whole utterances only: under realtime a speaker would see no text before the commit
    ModelCapabilities capabilities() const override { return {true, false, false}; } // transcription, realtime, speech

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = "encoder " + std::to_string(p.n_layer) + " layers of " + std::to_string(p.n_embd) + ", decoder " +
                          std::to_string(p.dec_layer) + " layers of " + std::to_string(p.dec_embd) + ", vocab " +
                          std::to_string(p.vocab_size) + ", whole utterance, " + std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        const Params & p = s_.p;
        SchedulerParams features; // units: PCM samples
        // a request is at most 30 s of audio when the server splits uploads (audio_chunking)
        features.max_batch_units = int64_t(features.max_batch_size) * 30 * p.sample_rate;
        SchedulerParams encoder;  // units: floats of mel frames
        // padded audio per batch (the encoder's scheduler), 240 s; a longer request runs alone
        encoder.max_batch_units = int64_t(240) * (p.sample_rate / p.hop_length) * p.n_mels;
        SchedulerParams decoder;  // units: floats of encoder frames, then tokens
        // A step takes a token of every request the stage holds. No budget: it would cut the
        // frames of a new request in two.
        decoder.max_batch_size  = decoder.max_slots;
        decoder.max_batch_units = std::numeric_limits<int64_t>::max();
        PipelineConfig config{{
            {"features", SchedulerKind::Simple, features, "encoder"},
            {"encoder",  SchedulerKind::Simple, encoder,  "decoder"},
            {"decoder",  SchedulerKind::Omni,   decoder,  ""},
        }};
        // Long uploads in chunks of up to 30 s (the default), cut at quiet points: a chunk is
        // one more utterance.
        config.audio_chunking.enabled = true;
        return config;
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "features") return std::make_unique<CohereTranscribe2FeaturesSimpleScheduler>(stage.params);
        if (stage.name == "encoder") {
            // the encoder's units are floats of mel frames
            return std::make_unique<CohereTranscribe2EncoderSimpleScheduler>(stage.params, kCallFrames * s_.p.subsampling * s_.p.n_mels);
        }
        if (stage.name == "decoder")  return std::make_unique<CohereTranscribe2DecoderOmniScheduler>(stage.params);
        throw std::invalid_argument("cohere-transcribe-2-asr-offline has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "features") return std::make_unique<CohereTranscribe2FeaturesModelRunner>(s_);
        if (stage.name == "encoder")  return std::make_unique<CohereTranscribe2EncoderModelRunner>(s_);
        if (stage.name == "decoder")  return std::make_unique<CohereTranscribe2DecoderModelRunner>(s_, stage.params);
        throw std::invalid_argument("cohere-transcribe-2-asr-offline has no stage " + stage.name);
    }

private:
    Shared                   s_;        // the runners hold references: the model outlives them
    std::unique_ptr<Weights> weights_;  // null when loaded without weights
    size_t                   n_tensors_;
};

} // namespace
} // namespace cohere_transcribe_2_asr_offline

std::unique_ptr<Model> load_cohere_transcribe_2_asr_offline(ModelLoader & ml, ggml_backend_dev_t device) {
    return cohere_transcribe_2_asr_offline::matches(ml)
               ? std::make_unique<cohere_transcribe_2_asr_offline::CohereTranscribe2Asr>(ml, device)
               : nullptr;
}

} // namespace vwedjat
