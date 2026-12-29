// Cohere Transcribe 2.0: speech recognition of whole utterances in 14 languages, a conformer
// encoder and an autoregressive Transformer decoder.
//
// Pipeline:  encoder [simple] -> decoder [omni]
//            encoder: PCM -> log-mel -> conformer -> projector (whole utterances, a batch padded
//                     to its longest) -> encoder frames
//            decoder: a request joins the batch with all its encoder frames (Prefill: its
//                     cross-attention K/V and the prompt), then takes a token a step with every
//                     other request being transcribed (Decode) until its transcript ends
//            The two stages run on their own threads.
//
// Checkpoint: CohereLabs/cohere-transcribe-2.0 as published, safetensors in bfloat16 with
// config.json, processor_config.json, generation_config.json and tokenizer.json.
//
// Transcription is greedy, verbatim and punctuated. Not implemented: the "clean" transcript
// mode and the word timestamp heads (aux_ctc.*).

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/cpu.hpp"
#include "core/graph.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

namespace vwedjat {
namespace cohere_transcribe_2 {
namespace {

//
// hparams: safetensors only (no GGUF of this model holds both the encoder and the decoder)
//

const char * const kConfigs[] = {"encoder_config.", "decoder_config."};
const std::string  kFeatures  = "processor_config.json:feature_extractor.";

uint32_t    u32(const ModelLoader & ml, const std::string & key) { return ml.get_u32({nullptr, key.c_str()}); }
float       f32(const ModelLoader & ml, const std::string & key) { return ml.get_f32({nullptr, key.c_str()}); }
std::string str(const ModelLoader & ml, const std::string & key) { return ml.get_str({nullptr, key.c_str()}); }

bool matches(const ModelLoader & ml) {
    return ml.format() == Format::Safetensors && ml.get_str({nullptr, "model_type"}, "") == "cohere_asr_v2";
}

Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate = u32(ml, kFeatures + "sampling_rate");
    p.n_mels      = u32(ml, kFeatures + "feature_size");
    p.n_fft       = u32(ml, kFeatures + "n_fft");
    p.win_length  = u32(ml, kFeatures + "win_length");
    p.hop_length  = u32(ml, kFeatures + "hop_length");
    p.preemph     = f32(ml, kFeatures + "preemphasis");
    p.dither      = f32(ml, kFeatures + "dither");
    p.max_clip_s  = u32(ml, kFeatures + "max_audio_clip_s");

    const std::string enc = kConfigs[0], dec = kConfigs[1];
    p.enc_embd      = u32(ml, enc + "hidden_size");
    p.enc_layers    = u32(ml, enc + "num_hidden_layers");
    p.enc_heads     = u32(ml, enc + "num_attention_heads");
    p.enc_ff        = u32(ml, enc + "intermediate_size");
    p.conv_kernel   = u32(ml, enc + "conv_kernel_size");
    p.sub_channels  = u32(ml, enc + "subsampling_conv_channels");
    p.enc_eps       = f32(ml, enc + "rms_norm_eps");
    p.enc_rope_base = f32(ml, enc + "rope_parameters.rope_theta");

    p.vocab_size    = u32(ml, dec + "vocab_size");
    p.dec_embd      = u32(ml, dec + "hidden_size");
    p.dec_layers    = u32(ml, dec + "num_hidden_layers");
    p.dec_heads     = u32(ml, dec + "num_attention_heads");
    p.dec_kv_heads  = u32(ml, dec + "num_key_value_heads");
    p.dec_head_dim  = u32(ml, dec + "head_dim");
    p.dec_ff        = u32(ml, dec + "intermediate_size");
    p.dec_eps       = f32(ml, dec + "rms_norm_eps");
    p.dec_rope_base = f32(ml, dec + "rope_parameters.rope_theta");
    p.eos_id        = u32(ml, "eos_token_id");
    p.start_id      = u32(ml, "decoder_start_token_id");
    p.max_length    = u32(ml, "generation_config.json:max_length");
    return p;
}

// Variants this code does not implement: refused, rather than loaded and computing garbage.
void check_supported(const ModelLoader & ml, const Params & p) {
    const auto refuse = [&](const std::string & why) { throw std::runtime_error("cohere-transcribe-2: " + ml.path() + ": " + why); };
    const auto expect_u32 = [&](const std::string & key, uint32_t want) {
        if (const uint32_t v = u32(ml, key); v != want) refuse(key + " = " + std::to_string(v) + ", only " + std::to_string(want) + " is supported");
    };
    const auto expect_str = [&](const std::string & key, const std::string & want) {
        if (const std::string v = str(ml, key); v != want) refuse(key + " = " + v + ", only " + want + " is supported");
    };
    const auto expect_bool = [&](const std::string & key, bool want) {
        if (ml.get_bool({nullptr, key.c_str()}) != want) refuse(key + " = " + (want ? "false" : "true") + " is not supported");
    };
    const std::string enc = kConfigs[0], dec = kConfigs[1];
    for (const std::string & c : {enc, dec}) {
        expect_str(c + "hidden_act", "silu");
        expect_str(c + "rope_parameters.rope_type", "default");
        expect_bool(c + "attention_bias", false);
    }
    expect_str(enc + "subsampling_act", "silu");
    expect_u32(enc + "subsampling_factor", 8);
    expect_u32(enc + "subsampling_conv_kernel_size", 3);
    expect_u32(enc + "subsampling_conv_stride", 2);
    expect_u32(enc + "num_mel_bins", p.n_mels);
    expect_bool(enc + "mlp_bias", true);
    expect_bool(enc + "convolution_bias", true);
    expect_bool(enc + "attention_output_bias", true);
    expect_bool(enc + "qk_norm", true);
    expect_bool(dec + "mlp_bias", false);
    expect_bool("tie_word_embeddings", true);
    if (f32(ml, enc + "feed_forward_residual_scale") != 0.5f) refuse("feed_forward_residual_scale must be 0.5");
    if (p.sample_rate == 0 || p.hop_length == 0 || p.max_clip_s == 0 || p.enc_heads == 0 || p.dec_heads == 0 || p.dec_kv_heads == 0) {
        refuse("a sample rate, hop length, clip length or number of heads of 0");
    }
    if (p.n_mels % 8 != 0) refuse(std::to_string(p.n_mels) + " mel bins, not a multiple of the subsampling factor 8");
    if (p.conv_kernel % 2 != 1) refuse("conv_kernel_size " + std::to_string(p.conv_kernel) + " is not odd");
    if (p.enc_embd % p.enc_heads != 0 || (p.enc_embd / p.enc_heads) % 2 != 0) refuse("encoder heads of an odd or fractional size");
    if (p.dec_heads % p.dec_kv_heads != 0) refuse("decoder heads that do not share their K/V heads evenly");
}

void load_tokenizer(const ModelLoader & ml, Shared & s) {
    s.vocab = ml.get_str_array({nullptr, "tokenizer.json:model.vocab"});
    if (s.vocab.size() != s.p.vocab_size || s.p.eos_id >= s.vocab.size() || s.p.start_id >= s.vocab.size()) {
        throw std::runtime_error("cohere-transcribe-2: " + ml.path() + ": tokenizer.json has " + std::to_string(s.vocab.size()) +
                                 " tokens, vocab_size is " + std::to_string(s.p.vocab_size) + ", eos_token_id " + std::to_string(s.p.eos_id) +
                                 ", decoder_start_token_id " + std::to_string(s.p.start_id));
    }
    s.special.assign(s.vocab.size(), false);
    for (size_t i = 0;; ++i) {
        const std::string at = "tokenizer.json:added_tokens." + std::to_string(i) + ".";
        const std::string content = ml.get_str({nullptr, (at + "content").c_str()}, "");
        if (content.empty()) break;
        const uint32_t id = u32(ml, at + "id");
        if (id >= s.vocab.size()) throw std::runtime_error("cohere-transcribe-2: " + ml.path() + ": added token " + content + " has id " + std::to_string(id));
        if (!ml.get_bool({nullptr, (at + "special").c_str()}, false)) continue;
        s.special[id]        = true;
        s.token_ids[content] = int32_t(id);
    }
    s.languages = ml.get_str_array({nullptr, "processor_config.json:prompt_slots.language.values"});
    for (const std::string & l : s.languages) prompt(s, l); // every token a prompt needs is there
    if (prompt(s, "").size() >= s.p.max_length) {
        throw std::runtime_error("cohere-transcribe-2: " + ml.path() + ": max_length " + std::to_string(s.p.max_length) + " leaves no room after the prompt");
    }
}

void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.enc = EncoderWeights::declare(ml, s.p);
    s.dec = DecoderWeights::declare(ml, s.p);
    ml.ignore_prefix("aux_ctc.");      // word timestamps
    ml.ignore_prefix("preprocessor."); // the filterbank and window in bf16: computed here, as the feature extractor does
    // fp8_scales.safetensors, next to the weights: activation scales for FP8 inference, by layer ("0.conv...")
    for (uint32_t l = 0; l < s.p.enc_layers; ++l) ml.ignore_prefix(std::to_string(l) + ".");
    weights  = ml.load(device);
    s.device = device;
}

//
// stage runners
//

// Stage "encoder". Each item is the whole PCM of one request (the stage's input is closed).
// Output: its encoder frames (dec_embd floats each) as features, all in one payload.
class CohereAsrEncoderModelRunner : public ModelRunner {
public:
    explicit CohereAsrEncoderModelRunner(const Shared & s) : s_(s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        fbank_   = std::make_unique<Fbank>(s.p);
        gr_      = std::make_unique<GraphRunner>(s.device);
        encoder_ = std::make_unique<Encoder>(s, *gr_);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) throw std::runtime_error("cohere-transcribe-2: the model was loaded without weights");
        // The server splits long uploads (pipeline_config().audio_chunking); a client of the
        // library must do so too. Such a request is alone in its batch (the scheduler's fits()).
        for (const StagePayload & in : inputs) {
            if (int64_t(in.pcm.size()) > s_.p.max_samples()) {
                throw std::runtime_error("cohere-transcribe-2: " + std::to_string(in.pcm.size() / s_.p.sample_rate) +
                                         " s of audio, the model takes at most " + std::to_string(s_.p.max_clip_s) + " s at once");
            }
        }
        const std::vector<std::vector<float>> features = compute_features(inputs);
        std::vector<std::vector<float>> frames;
        encoder_->forward(features, frames);
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload data;
            data.features = std::move(frames[i]);
            out.push_back({batch.items[i].id, std::move(data), true});
        }
        return out;
    }

private:
    // The device waits for these: a thread per clip, up to the CPUs there are.
    std::vector<std::vector<float>> compute_features(const std::vector<StagePayload> & inputs) const {
        metrics::Span span("features");
        std::vector<std::vector<float>> out(inputs.size());
        std::vector<std::exception_ptr> errors(inputs.size());
        std::atomic<size_t>             next{0};
        const auto work = [&] {
            for (size_t i = next++; i < inputs.size(); i = next++) {
                try {
                    out[i] = fbank_->compute(inputs[i].pcm);
                } catch (...) {
                    errors[i] = std::current_exception();
                }
            }
        };
        std::vector<std::thread> threads;
        for (size_t i = 1; i < std::min(inputs.size(), size_t(effective_cpu_count())); ++i) threads.emplace_back(work);
        work();
        for (std::thread & t : threads) t.join();
        for (const std::exception_ptr & e : errors) {
            if (e) std::rethrow_exception(e);
        }
        return out;
    }

    const Shared &               s_;
    std::unique_ptr<Fbank>       fbank_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Encoder>     encoder_;
};

// Stage "decoder". A Prefill item is all the encoder frames of a request, a Decode item one
// more token of its transcript. A batch mixes both: two graphs, a step of each request.
//
// A request ends in Decode only. Its frames can come before the message that closes its
// input, and the stage would take that message, after the request ended, for a new request.
class CohereAsrDecoderModelRunner : public ModelRunner {
public:
    CohereAsrDecoderModelRunner(const Shared & s, int max_slots) : s_(s), slots_(size_t(max_slots)) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_      = std::make_unique<GraphRunner>(s.device);
        decoder_ = std::make_unique<Decoder>(s, *gr_, max_slots);
        // TODO: the request's "language" once stages see request params; until then the model detects it
        prompt_ = prompt(s, "");
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!decoder_) throw std::runtime_error("cohere-transcribe-2: the model was loaded without weights");
        const Params & p = s_.p;
        std::vector<ModelRunnerOutput>    out;
        std::vector<Decoder::Source>      sources;
        std::vector<std::vector<int32_t>> tokens;
        std::vector<int>                  joining, going; // slots
        std::vector<size_t>               going_out;      // their outputs
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            Slot & st = slots_.at(size_t(item.slot));
            if (holds_.is_new(item.slot, item.id)) st = Slot{};
            out.push_back({item.id, {}, false});
            if (item.phase == Phase::Prefill) {
                const std::vector<float> & enc = inputs[i].features;
                if (item.pos != 0 || st.started || enc.empty() || enc.size() % p.dec_embd != 0) {
                    throw std::logic_error("cohere-transcribe-2: " + std::to_string(enc.size()) + " encoder floats at " + std::to_string(item.pos) +
                                           ", expected all the frames of a request, " + std::to_string(p.dec_embd) + " each, at once");
                }
                sources.push_back({item.slot, enc.data(), int(enc.size() / p.dec_embd)});
                joining.push_back(item.slot);
                st.started = true;
                continue;
            }
            // no encoder frames: the audio was too short for one
            if (!st.started || ended(st)) {
                end(st, out.back());
                continue;
            }
            out.back().data.text = st.text.add(s_, st.next);
            if (decoder_->n_past(item.slot) + 1 >= int(p.max_length)) { // with this token, not read yet
                end(st, out.back());
                continue;
            }
            going.push_back(item.slot);
            going_out.push_back(out.size() - 1);
            tokens.push_back({st.next});
        }
        if (!going.empty()) {
            step(going, tokens);
            for (size_t k = 0; k < going.size(); ++k) {
                Slot & st = slots_[size_t(going[k])];
                if (ended(st)) end(st, out[going_out[k]]);
            }
        }
        if (!joining.empty()) {
            decoder_->begin(sources);
            step(joining, std::vector<std::vector<int32_t>>(joining.size(), prompt_));
        }
        return out;
    }

private:
    struct Slot {
        bool        started = false; // its cross-attention and prompt are in the decoder
        int32_t     next    = -1;    // the token that follows what the decoder has read
        Detokenizer text;
    };

    bool ended(const Slot & st) const { return st.next == int32_t(s_.p.eos_id); }
    void end(Slot & st, ModelRunnerOutput & out) {
        out.data.text += st.text.finish();
        out.finished = true;
    }
    // greedy: the most likely next token of each slot, the first of equals
    void step(const std::vector<int> & slots, const std::vector<std::vector<int32_t>> & tokens) {
        decoder_->forward(slots, tokens, logits_);
        const auto V = std::ptrdiff_t(s_.p.vocab_size);
        for (size_t k = 0; k < slots.size(); ++k) {
            const auto first = logits_.begin() + std::ptrdiff_t(k) * V;
            slots_[size_t(slots[k])].next = int32_t(std::max_element(first, first + V) - first);
        }
    }

    const Shared &               s_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Decoder>     decoder_;
    std::vector<int32_t>         prompt_;
    SlotRequests                 holds_;
    std::vector<Slot>            slots_;
    std::vector<float>           logits_;
};

//
// schedulers
//

// encoder: its memory and work follow the batch padded to its longest request, so the
// requests closest in length to the oldest join it first, while the padded batch stays
// within max_batch_units samples. One longer than the model takes runs alone: it fails
// without the others.
class CohereAsrEncoderSimpleScheduler : public SimpleScheduler {
public:
    CohereAsrEncoderSimpleScheduler(const SchedulerParams & params, int64_t max_samples) : SimpleScheduler(params), max_samples_(max_samples) {}
    const char * name() const override { return "cohere_asr_encoder_simple_scheduler"; }

protected:
    void order_tail(const Request & oldest, ReadyIterator first, ReadyIterator last) const override {
        const auto distance = [&](const Request * r) { return std::abs(r->n_pending - oldest.n_pending); };
        std::stable_sort(first, last, [&](const Request * a, const Request * b) { return distance(a) < distance(b); });
    }
    bool fits(const ScheduleBatch & batch, const Request & /*r*/, int64_t n) const override {
        int64_t longest = n;
        for (const BatchItem & item : batch.items) longest = std::max(longest, item.n_units);
        return longest <= max_samples_ && longest * int64_t(batch.items.size() + 1) <= params().max_batch_units;
    }

private:
    const int64_t max_samples_;
};

// decoder: OmniScheduler gives every request being transcribed its next token, then lets
// waiting ones join while the batch has room. Prefill units are floats of encoder output,
// not prompt tokens: a request joins with all of them or not at all, so prefill_chunk does
// not apply and max_batch_units must never cut one (kNoUnitLimit).
class CohereAsrDecoderOmniScheduler : public OmniScheduler {
public:
    using OmniScheduler::OmniScheduler;
    const char * name() const override { return "cohere_asr_decoder_omni_scheduler"; }

protected:
    int64_t prefill_units(const Request & r) const override { return r.n_pending; }
};

constexpr int64_t kNoUnitLimit = int64_t(1) << 40;

//
// model
//

class CohereTranscribe2 : public Model {
public:
    CohereTranscribe2(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) { load(ml, device, s_, weights_); }

    const char * arch() const override { return "cohere-transcribe-2"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }
    // whole utterances only: under realtime a speaker would see no text before the commit
    ModelCapabilities capabilities() const override { return {true, false, false}; } // transcription, realtime, speech

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = "encoder " + std::to_string(p.enc_layers) + " layers of " + std::to_string(p.enc_embd) + ", decoder " +
                          std::to_string(p.dec_layers) + " layers of " + std::to_string(p.dec_embd) + ", vocab " +
                          std::to_string(p.vocab_size) + ", " + std::to_string(s_.languages.size()) + " languages, up to " +
                          std::to_string(p.max_clip_s) + " s of audio and " + std::to_string(p.max_length) + " tokens, " +
                          std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " + std::to_string(weights_->bytes() >> 20) +
                   " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        // TODO: tune the limits; these bound the memory (a decoder slot holds about 43 MiB of K/V)
        SchedulerParams enc; // units: PCM samples in, encoder floats out
        enc.max_slots       = 64;
        enc.max_batch_size  = 16;
        enc.max_batch_units = int64_t(240) * s_.p.sample_rate; // padded audio per batch (the encoder's scheduler)
        SchedulerParams dec; // units: encoder floats in Prefill, tokens in Decode
        dec.max_slots       = 16;
        dec.max_batch_size  = 16;
        dec.max_batch_units = kNoUnitLimit;
        PipelineConfig config{{
            {"encoder", SchedulerKind::Simple, enc, "decoder"},
            {"decoder", SchedulerKind::Omni, dec, ""},
        }};
        config.audio_chunking.enabled          = true;
        config.audio_chunking.max_audio_clip_s = double(s_.p.max_clip_s);
        return config;
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "encoder") return std::make_unique<CohereAsrEncoderSimpleScheduler>(stage.params, s_.p.max_samples());
        if (stage.name == "decoder") return std::make_unique<CohereAsrDecoderOmniScheduler>(stage.params);
        throw std::invalid_argument("cohere-transcribe-2 has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "encoder") return std::make_unique<CohereAsrEncoderModelRunner>(s_);
        if (stage.name == "decoder") return std::make_unique<CohereAsrDecoderModelRunner>(s_, stage.params.max_slots);
        throw std::invalid_argument("cohere-transcribe-2 has no stage " + stage.name);
    }

private:
    Shared                   s_;
    std::unique_ptr<Weights> weights_;
    size_t                   n_tensors_;
};

} // namespace

void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.p = load_params(ml);
    check_supported(ml, s.p);
    load_tokenizer(ml, s);
    if (device) load_weights(ml, device, s, weights);
}

} // namespace cohere_transcribe_2

std::unique_ptr<Model> load_cohere_transcribe_2(ModelLoader & ml, ggml_backend_dev_t device) {
    return cohere_transcribe_2::matches(ml) ? std::make_unique<cohere_transcribe_2::CohereTranscribe2>(ml, device) : nullptr;
}

} // namespace vwedjat
