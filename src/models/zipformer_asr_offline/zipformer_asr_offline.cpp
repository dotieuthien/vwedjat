// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Offline Zipformer2 transducer (icefall egs/librispeech/ASR/zipformer, non-causal).
//
// Pipeline:  encoder [simple] -> decoder [simple]
//            encoder: PCM -> Kaldi fbank -> encoder (whole utterances, a batch padded to its
//                     longest) -> encoder frames; the fbank runs in the graph on CUDA
//            decoder: encoder frames -> greedy search -> text
//            The two stages run on their own threads: the decoder searches one batch on
//            the CPU while the encoder runs the next on the device.
//
// Checkpoint: a folder of config.json + model.safetensors, as
// tools/convert/zipformer_to_safetensors.py --causal 0 writes it from an icefall checkpoint
// (e.g. Zengwei/icefall-asr-librispeech-zipformer-2023-05-15).
//
// Decoding as icefall's pretrained.py: the fbank of the whole utterance, one encoder
// pass, greedy search.

#include "models/zipformer_asr_offline/zipformer_asr_offline.hpp"

#include <vwedjat/schedulers.hpp>
#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>

#include "core/cpu.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <thread>

namespace vwedjat {
namespace zipformer_asr_offline {
namespace {

//
// hparams: config.json only (no GGUF schema yet)
//

const Key kArch {nullptr, "architecture"};

std::string key_at(const std::string & path, size_t i) { return path + "." + std::to_string(i); }

// a list of config.json integers ("encoder.encoder_dim"), read element by element
std::vector<uint32_t> u32_list(const ModelLoader & ml, const std::string & path) {
    std::vector<uint32_t> out;
    for (size_t i = 0;; ++i) {
        const std::string k = key_at(path, i);
        const uint32_t v = ml.get_u32({nullptr, k.c_str()}, 0);
        if (v == 0) break;
        out.push_back(v);
    }
    return out;
}

uint32_t u32(const ModelLoader & ml, const char * key) { return ml.get_u32({nullptr, key}); }

bool matches(const ModelLoader & ml) {
    return ml.format() == Format::Safetensors && ml.get_str(kArch, "") == "zipformer2-transducer" &&
           !ml.get_bool({nullptr, "encoder.causal"}, true);
}

Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate      = u32(ml, "sample_rate");
    p.n_mels           = u32(ml, "fbank.num_mel_bins");
    p.frame_length_ms  = ml.get_f32({nullptr, "fbank.frame_length_ms"}, 25.0f);
    p.frame_shift_ms   = ml.get_f32({nullptr, "fbank.frame_shift_ms"}, 10.0f);
    p.preemph          = ml.get_f32({nullptr, "fbank.preemph_coeff"}, 0.97f);
    p.remove_dc_offset = ml.get_bool({nullptr, "fbank.remove_dc_offset"}, true);
    p.low_freq         = ml.get_f32({nullptr, "fbank.low_freq"}, 20.0f);
    p.high_freq        = ml.get_f32({nullptr, "fbank.high_freq"}, -400.0f);

    p.n_layers     = u32_list(ml, "encoder.num_encoder_layers");
    p.downsampling = u32_list(ml, "encoder.downsampling_factor");
    p.ff_dim       = u32_list(ml, "encoder.feedforward_dim");
    p.n_heads      = u32_list(ml, "encoder.num_heads");
    p.dim          = u32_list(ml, "encoder.encoder_dim");
    p.kernel       = u32_list(ml, "encoder.cnn_module_kernel");
    p.query_head_dim      = u32(ml, "encoder.query_head_dim");
    p.value_head_dim      = u32(ml, "encoder.value_head_dim");
    p.pos_head_dim        = u32(ml, "encoder.pos_head_dim");
    p.pos_dim             = u32(ml, "encoder.pos_dim");
    p.output_downsampling = u32(ml, "encoder.output_downsampling_factor");

    p.vocab_size  = u32(ml, "decoder.vocab_size");
    p.decoder_dim = u32(ml, "decoder.decoder_dim");
    p.context     = u32(ml, "decoder.context_size");
    p.blank_id    = ml.get_u32({nullptr, "decoder.blank_id"}, 0);
    p.joiner_dim  = u32(ml, "joiner.joiner_dim");
    return p;
}

// Variants this code does not implement: refused, rather than loaded and computing garbage.
void check_supported(const ModelLoader & ml, const Params & p) {
    auto refuse = [&](const std::string & why) {
        throw std::runtime_error("zipformer-asr-offline: " + ml.path() + ": " + why);
    };
    const size_t n = p.dim.size();
    if (n == 0 || p.n_layers.size() != n || p.downsampling.size() != n || p.ff_dim.size() != n ||
        p.n_heads.size() != n || p.kernel.size() != n) {
        refuse("the encoder.* lists do not have one value per stack");
    }
    if (ml.get_bool({nullptr, "fbank.snip_edges"}, false)) refuse("fbank.snip_edges = true is not supported");
    if (ml.get_str({nullptr, "fbank.window_type"}, "povey") != "povey") refuse("only the povey fbank window is supported");
    if (!ml.get_bool({nullptr, "fbank.round_to_power_of_two"}, true)) refuse("fbank.round_to_power_of_two = false is not supported");
    if (ml.get_bool({nullptr, "fbank.use_energy"}, false) || !ml.get_bool({nullptr, "fbank.use_log_fbank"}, true) ||
        !ml.get_bool({nullptr, "fbank.use_power"}, true)) {
        refuse("only log power filterbanks without energy are supported");
    }
    if (p.output_downsampling != 2) refuse("encoder.output_downsampling_factor must be 2");
    if (p.context != 2 || p.decoder_dim % 4 != 0) refuse("the decoder must have context_size 2 and groups of 4 channels");
    for (size_t i = 0; i < n; ++i) {
        if (p.dim[i] % 4 != 0) refuse("encoder_dim must be a multiple of 4");
        if (p.kernel[i] % 2 != 1) refuse("cnn_module_kernel must be odd");
    }
    if (p.pos_dim % 2 != 0) refuse("pos_dim must be even");
}

void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    check_supported(ml, s.p);
    s.tokens = ml.get_str_array({nullptr, "tokens"});
    if (s.tokens.size() != s.p.vocab_size) {
        throw std::runtime_error("zipformer-asr-offline: " + ml.path() + ": " + std::to_string(s.tokens.size()) +
                                 " tokens, vocab_size " + std::to_string(s.p.vocab_size));
    }
    s.enc = EncoderWeights::declare(ml, s.p);
    s.dec = DecoderWeights::read(ml, s.p);
    weights  = ml.load(device);
    s.device = device;
}

//
// stage runners
//

// fn(i) for i < n, spread over the hardware threads; rethrows the first error
template <typename Fn>
void parallel_for(size_t n, Fn fn) {
    const size_t n_threads = std::min<size_t>(n, size_t(effective_cpu_count()));
    if (n_threads <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::vector<std::exception_ptr> errors(n_threads);
    auto part = [&](size_t k) {
        try {
            for (size_t i = n * k / n_threads; i < n * (k + 1) / n_threads; ++i) fn(i);
        } catch (...) {
            errors[k] = std::current_exception();
        }
    };
    std::vector<std::thread> threads;
    for (size_t k = 1; k < n_threads; ++k) threads.emplace_back(part, k);
    part(0);
    for (std::thread & t : threads) t.join();
    for (const std::exception_ptr & e : errors) {
        if (e) std::rethrow_exception(e);
    }
}

// On CUDA the GPU does everything: the fbank in the encoder's graph, the greedy search in
// graphs it replays, so that the CPU only launches work. On the CPU and on Metal, the C++
// fbank and greedy search on the CPU threads: a few ms per utterance there, and the graph
// fbank was no faster on Metal.
bool all_on_device(ggml_backend_dev_t dev) {
    return std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) == "CUDA";
}

// Stage "encoder". Each item is the whole PCM of one request (the stage's input is
// closed). Output: its encoder frames (joiner_dim floats each) as features.
class ZipformerOfflineEncoderModelRunner : public ModelRunner {
public:
    explicit ZipformerOfflineEncoderModelRunner(const Shared & s) : fbank_(s.p) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_       = std::make_unique<GraphRunner>(s.device);
        encoder_  = std::make_unique<Encoder>(s, *gr_);
        in_graph_ = all_on_device(s.device);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) throw std::runtime_error("zipformer-asr-offline: the model was loaded without weights");
        const size_t n = batch.items.size();
        // The attention is quadratic in the length: the server splits long uploads into chunks
        // (pipeline_config().audio_chunking), so a request is at most max_audio_clip_s long.
        if (in_graph_) {
            std::vector<const std::vector<float> *> pcm;
            for (const StagePayload & in : inputs) pcm.push_back(&in.pcm);
            encoder_->forward_pcm(pcm, enc_); // fbank and encoder of the whole batch in one graph
        } else {
            std::vector<std::vector<float>> feats(n);
            {
                metrics::Span span("features");
                parallel_for(n, [&](size_t i) {
                    const std::vector<float> & pcm = inputs[i].pcm;
                    const int64_t len = int64_t(pcm.size());
                    fbank_.compute(pcm, 0, len, 0, fbank_.frames_ready(len, /*ended =*/ true), feats[i]);
                });
            }
            encoder_->forward(feats, enc_);
        }
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < n; ++i) {
            StagePayload frames;
            frames.features = std::move(enc_[i]);
            out.push_back({batch.items[i].id, std::move(frames), true});
        }
        return out;
    }

private:
    Fbank                           fbank_;
    std::unique_ptr<GraphRunner>    gr_;
    std::unique_ptr<Encoder>        encoder_;
    bool                            in_graph_ = false;
    std::vector<std::vector<float>> enc_;
};

// Stage "decoder". Each item is the encoder frames of one request; output: its text.
// Greedy search on the device (all_on_device), or on the CPU threads, each thread's share
// of the batch in one pass per frame.
class ZipformerOfflineDecoderModelRunner : public ModelRunner {
public:
    ZipformerOfflineDecoderModelRunner(const Shared & s, int max_slots) : s_(s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        decoder_ = std::make_unique<Decoder>(s, max_slots);
        if (all_on_device(s.device)) gr_ = std::make_unique<GraphRunner>(s.device);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!decoder_) throw std::runtime_error("zipformer-asr-offline: the model was loaded without weights");
        metrics::Span span("decoder");
        const size_t n = batch.items.size(), J = s_.p.joiner_dim;
        for (size_t i = 0; i < n; ++i) {
            if (inputs[i].features.size() % J != 0) {
                throw std::logic_error("zipformer-asr-offline: " + std::to_string(inputs[i].features.size()) +
                                       " encoder floats, not frames of " + std::to_string(J));
            }
        }
        std::vector<std::vector<int32_t>> tokens(n);
        if (gr_) {
            std::vector<const float *> enc;
            std::vector<int> frames;
            for (size_t i = 0; i < n; ++i) {
                decoder_->reset_slot(batch.items[i].slot);
                enc.push_back(inputs[i].features.data());
                frames.push_back(int(inputs[i].features.size() / J));
            }
            tokens = decoder_->greedy_graph(*gr_, enc, frames);
        } else {
            search_on_threads(batch, inputs, tokens);
        }
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < n; ++i) {
            StagePayload text;
            text.text = decoder_->detokenize(batch.items[i].slot, tokens[i]);
            out.push_back({batch.items[i].id, std::move(text), true});
        }
        return out;
    }

private:
    void search_on_threads(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs,
                           std::vector<std::vector<int32_t>> & tokens) {
        const size_t n = batch.items.size(), J = s_.p.joiner_dim;
        const size_t n_threads = std::min<size_t>(n, size_t(effective_cpu_count()));
        parallel_for(n_threads, [&](size_t k) {
            std::vector<int> slots, frames;
            std::vector<const float *> enc;
            for (size_t i = n * k / n_threads; i < n * (k + 1) / n_threads; ++i) {
                decoder_->reset_slot(batch.items[i].slot);
                slots.push_back(batch.items[i].slot);
                enc.push_back(inputs[i].features.data());
                frames.push_back(int(inputs[i].features.size() / J));
            }
            std::vector<std::vector<int32_t>> found = decoder_->greedy(slots, enc, frames);
            for (size_t j = 0; j < found.size(); ++j) tokens[n * k / n_threads + j] = std::move(found[j]);
        });
    }

    const Shared &               s_;
    std::unique_ptr<Decoder>     decoder_;
    std::unique_ptr<GraphRunner> gr_; // the greedy search on the device
};

//
// schedulers
//

// encoder: its memory and work follow the batch padded to its longest request. So the
// requests closest in length to the oldest join it first, while the padded batch stays
// within max_batch_units samples.
class ZipformerOfflineEncoderSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "zipformer_offline_encoder_simple_scheduler"; }

protected:
    void order_tail(const Request & oldest, ReadyIterator first, ReadyIterator last) const override {
        const auto distance = [&](const Request * r) { return std::abs(r->n_pending - oldest.n_pending); };
        std::stable_sort(first, last, [&](const Request * a, const Request * b) { return distance(a) < distance(b); });
    }
    bool fits(const ScheduleBatch & batch, const Request & /*r*/, int64_t n) const override {
        int64_t longest = n;
        for (const BatchItem & item : batch.items) longest = std::max(longest, item.n_units);
        return longest * int64_t(batch.items.size() + 1) <= params().max_batch_units;
    }
};

// decoder: the greedy search takes its frames unpadded, so SimpleScheduler's budget suits it
class ZipformerOfflineDecoderSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "zipformer_offline_decoder_simple_scheduler"; }
};

//
// model
//

class ZipformerOffline : public Model {
public:
    ZipformerOffline(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        load(ml, device, s_, weights_);
    }

    const char * arch() const override { return "zipformer-asr-offline"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }
    // whole utterances only: under realtime a speaker would see no text before the commit
    ModelCapabilities capabilities() const override { return {Capability::Transcription}; }

    std::string describe() const override {
        const Params & p = s_.p;
        uint32_t layers = 0;
        for (uint32_t n : p.n_layers) layers += n;
        std::string out = std::to_string(p.dim.size()) + " stacks, " + std::to_string(layers) + " layers, dim up to " +
                          std::to_string(p.max_dim()) + ", vocab " + std::to_string(p.vocab_size) + ", whole utterance, " +
                          std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        // Big batches: a batch costs some 2000 kernel launches whatever its size. The padded
        // budget bounds its time and memory: long clips run in smaller batches, and past it
        // mixed lengths only add padding. The slots are the requests the encoder's scheduler
        // chooses from: with several batches' worth it finds clips of similar length.
        SchedulerParams enc; // units: PCM samples in, encoder floats out
        enc.max_slots       = 128;
        enc.max_batch_size  = 32;
        enc.max_batch_units = int64_t(240) * s_.p.sample_rate; // padded audio per batch (the encoder's scheduler); a longer one runs alone
        SchedulerParams dec; // units: encoder floats in, text bytes out
        dec.max_slots       = 128;
        dec.max_batch_size  = 64;
        dec.max_batch_units = int64_t(64) * 30 * 25 * s_.p.joiner_dim; // 64 requests of 30 s at 25 encoder frames per second
        PipelineConfig config{{
            {"encoder", SchedulerKind::Simple, enc, "decoder"},
            {"decoder", SchedulerKind::Simple, dec, ""},
        }};
        // Long uploads in chunks of up to 30 s (the default), cut at quiet points: a chunk is
        // one more utterance.
        config.audio_chunking.enabled = true;
        return config;
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "encoder") return std::make_unique<ZipformerOfflineEncoderSimpleScheduler>(stage.params);
        if (stage.name == "decoder") return std::make_unique<ZipformerOfflineDecoderSimpleScheduler>(stage.params);
        throw std::invalid_argument("zipformer-asr-offline has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "encoder") return std::make_unique<ZipformerOfflineEncoderModelRunner>(s_);
        if (stage.name == "decoder") return std::make_unique<ZipformerOfflineDecoderModelRunner>(s_, stage.params.max_slots);
        throw std::invalid_argument("zipformer-asr-offline has no stage " + stage.name);
    }

private:
    Shared                   s_;
    std::unique_ptr<Weights> weights_;
    size_t                   n_tensors_;
};

} // namespace

void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.p = load_params(ml);
    if (device) load_weights(ml, device, s, weights);
}

} // namespace zipformer_asr_offline

std::unique_ptr<Model> load_zipformer_asr_offline(ModelLoader & ml, ggml_backend_dev_t device) {
    return zipformer_asr_offline::matches(ml) ? std::make_unique<zipformer_asr_offline::ZipformerOffline>(ml, device) : nullptr;
}

} // namespace vwedjat
