// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// Moshi, full-duplex speech-to-speech (kyutai/moshiko-pytorch-bf16, moshika-*): the
// user's audio goes in as it is spoken, the assistant's audio and text come out at the
// same 12.5 Hz frame rate. Greedy decoding.
//
// Pipeline:
//   mimi_encoder [session]  PCM 24 kHz, 1920 samples per frame -> 8 user codes
//   lm           [session]  8 user codes -> text token + 8 assistant codes of the frame before
//   mimi_decoder [session]  text token + 8 codes -> 1920 samples + the token's text
//
// The LM's input at each step depends on its own output at the step before (FrameAligner),
// which stays inside the lm stage; it runs the Temporal Transformer and the DepFormer as
// two graphs.
//
// Checkpoint: one GGUF holding the LM, the Mimi codec and the text vocabulary, as
// tools/convert/moshi_to_gguf.py writes it. Its keys and tensor names below are that
// converter's contract.

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <vwedjat/model.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace vwedjat {
namespace moshi_s2s_streaming {

//
// frame alignment, text
//

FrameAligner::FrameAligner(int dep_q, int32_t text_init, int32_t audio_init)
    : n_(dep_q), text_init_(text_init), audio_init_(audio_init) {
    reset();
}

void FrameAligner::reset() {
    frame_.assign(size_t(1 + 2 * n_), audio_init_);
    frame_[0] = text_init_;
    user_.clear();
    previous_.assign(size_t(n_), audio_init_);
    t_ = 0;
}

const std::vector<int32_t> & FrameAligner::input(const std::vector<int32_t> & user) {
    if (int(user.size()) != n_) {
        throw std::logic_error("moshi-s2s-streaming: " + std::to_string(user.size()) + " user codes for a step, expected " +
                               std::to_string(n_));
    }
    // user codebook 0 of this frame; codebooks 1.. of the frame before, once there is one
    if (t_ > 0) frame_[size_t(n_ + 1)] = user[0];
    if (t_ > 1) std::copy(previous_.begin() + 1, previous_.end(), frame_.begin() + n_ + 2);
    user_ = user;
    return frame_;
}

std::vector<int32_t> FrameAligner::commit(const std::vector<int32_t> & generated) {
    if (int(generated.size()) != 1 + n_ || int(user_.size()) != n_) {
        throw std::logic_error("moshi-s2s-streaming: FrameAligner::commit needs input() first and " +
                               std::to_string(1 + n_) + " generated tokens, got " + std::to_string(generated.size()));
    }
    std::vector<int32_t> aligned;
    if (t_ > 0) {
        aligned    = generated;
        aligned[0] = frame_[0];
        aligned[1] = frame_[1];
    }
    // The raw G[t] is the next input: feeding back the aligned frame would shift the
    // codebooks against each other. At step 0 only text and codebook 0 are real.
    std::copy_n(generated.begin(), t_ == 0 ? 2 : n_ + 1, frame_.begin());
    previous_ = user_;
    user_.clear();
    ++t_;
    return aligned;
}

std::string Vocab::piece(int32_t id) const {
    if (id < 0 || size_t(id) >= pieces_.size()) {
        throw std::runtime_error("moshi-s2s-streaming: text token " + std::to_string(id) + " outside the vocabulary of " +
                                 std::to_string(pieces_.size()));
    }
    if (id == 0 || id == 3) return {}; // padding, which Moshi's server does not print
    std::string s = pieces_[size_t(id)];
    const std::string marker = "\xe2\x96\x81"; // U+2581, SentencePiece's word boundary
    for (size_t i = s.find(marker); i != std::string::npos; i = s.find(marker, i + 1)) s.replace(i, marker.size(), " ");
    return s;
}

namespace {

//
// hparams: GGUF only
//

const Key kArch          {"general.architecture",          nullptr};
const Key kDim           {"moshi.dim",                     nullptr};
const Key kTextCard      {"moshi.text_card",               nullptr};
const Key kCard          {"moshi.card",                    nullptr};
const Key kNq            {"moshi.n_q",                     nullptr};
const Key kDepQ          {"moshi.dep_q",                   nullptr};
const Key kLayers        {"moshi.num_layers",              nullptr};
const Key kHeads         {"moshi.num_heads",               nullptr};
const Key kContext       {"moshi.context",                 nullptr};
const Key kFfnDim        {"moshi.ffn_dim",                 nullptr};
const Key kDepDim        {"moshi.depformer_dim",           nullptr};
const Key kDepLayers     {"moshi.depformer_num_layers",    nullptr};
const Key kDepHeads      {"moshi.depformer_num_heads",     nullptr};
const Key kDepFfnDim     {"moshi.depformer_ffn_dim",       nullptr};
const Key kAcousticDelay {"moshi.acoustic_delay",          nullptr};
const Key kMimiVersion   {"mimi.version",                  nullptr};
const Key kTokens        {"tokenizer.ggml.tokens",         nullptr};

// Each slot of the lm stage holds Params::kv_bytes() of K/V (3000 MiB for Moshi 7B).
constexpr int kMaxSlots = 2;

bool matches(const ModelLoader & ml) {
    return ml.format() == Format::GGUF && ml.get_str(kArch, "") == "moshi";
}

void refuse(const ModelLoader & ml, const std::string & why) {
    throw std::runtime_error("moshi-s2s-streaming: " + ml.path() + ": " + why);
}

Params load_params(const ModelLoader & ml) {
    // An LM-only GGUF (no Mimi, no vocabulary) has the same architecture name.
    if (ml.get_u32(kMimiVersion, 0) == 0) {
        refuse(ml, "no mimi.version: convert with tools/convert/moshi_to_gguf.py, which writes the LM, Mimi and the "
                   "tokenizer into one file");
    }
    Params p;
    p.dim            = ml.get_u32(kDim);
    p.text_card      = ml.get_u32(kTextCard);
    p.card           = ml.get_u32(kCard);
    p.n_q            = ml.get_u32(kNq);
    p.dep_q          = ml.get_u32(kDepQ);
    p.n_layers       = ml.get_u32(kLayers);
    p.n_heads        = ml.get_u32(kHeads);
    p.context        = ml.get_u32(kContext);
    p.ffn_dim        = ml.get_u32(kFfnDim);
    p.dep_dim        = ml.get_u32(kDepDim);
    p.dep_layers     = ml.get_u32(kDepLayers);
    p.dep_heads      = ml.get_u32(kDepHeads);
    p.dep_ffn_dim    = ml.get_u32(kDepFfnDim);
    p.acoustic_delay = ml.get_u32(kAcousticDelay);
    return p;
}

// Variants this code does not implement: refused, rather than loaded and computing garbage.
void check_supported(const ModelLoader & ml, const Params & p, size_t n_pieces) {
    using M = MimiParams;
    const uint32_t version = ml.get_u32(kMimiVersion);
    if (version != 1) refuse(ml, "mimi.version " + std::to_string(version) + ", only 1 is supported");
    if (p.dep_q != uint32_t(M::n_q)) {
        refuse(ml, "moshi.dep_q " + std::to_string(p.dep_q) + ", Mimi has " + std::to_string(M::n_q) + " codebooks");
    }
    if (p.n_q != 2 * p.dep_q) {
        refuse(ml, "moshi.n_q " + std::to_string(p.n_q) + ", expected two audio streams of moshi.dep_q " +
                       std::to_string(p.dep_q) + " codebooks");
    }
    if (p.card != uint32_t(M::card)) {
        refuse(ml, "moshi.card " + std::to_string(p.card) + ", Mimi has " + std::to_string(M::card) + " codes per codebook");
    }
    if (p.acoustic_delay != 1) {
        refuse(ml, "moshi.acoustic_delay " + std::to_string(p.acoustic_delay) + ", only 1 frame is supported");
    }
    if (n_pieces != p.text_card) {
        refuse(ml, std::to_string(n_pieces) + " tokenizer pieces, moshi.text_card " + std::to_string(p.text_card));
    }
    if (p.dim == 0 || p.n_heads == 0 || p.dim % (2 * p.n_heads) != 0 || p.dep_dim == 0 || p.dep_heads == 0 ||
        p.dep_dim % (2 * p.dep_heads) != 0) {
        refuse(ml, "the attention widths are not split into heads of an even size");
    }
    if (p.context == 0 || p.n_layers == 0 || p.dep_layers == 0) refuse(ml, "empty transformer");
}

//
// stage runners
//

// Each item is one frame of a stream's PCM -> its user codes. A tail shorter than a
// frame, at the end of the stream, is dropped: no silence is made up.
class MimiEncoderModelRunner : public ModelRunner {
public:
    MimiEncoderModelRunner(const Shared & s, int max_slots) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_    = std::make_unique<GraphRunner>(s.device);
        codec_ = std::make_unique<MimiCodec>(s, *gr_, MimiCodec::Side::Encoder, max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!codec_) throw std::runtime_error("moshi-s2s-streaming: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            if (item.pos == 0) codec_->reset_slot(item.slot);
            if (item.phase == Phase::Decode) {
                out.push_back({item.id, {}, true});
                continue;
            }
            const std::vector<float> & pcm = inputs[i].pcm;
            if (int64_t(pcm.size()) > MimiParams::frame_samples) {
                throw std::logic_error("moshi-s2s-streaming: " + std::to_string(pcm.size()) + " samples for one Mimi frame");
            }
            StagePayload codes;
            if (int64_t(pcm.size()) == MimiParams::frame_samples) codes.tokens = codec_->encode(item.slot, pcm.data());
            out.push_back({item.id, std::move(codes), false});
        }
        return out;
    }

private:
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<MimiCodec>   codec_;
};

// Each item is one frame of user codes -> nothing at a stream's first step, then the
// aligned output frame before it.
class LmModelRunner : public ModelRunner {
public:
    LmModelRunner(const Shared & s, int max_slots)
        : aligners_(size_t(max_slots), FrameAligner(int(s.p.dep_q), int32_t(s.p.text_card), int32_t(s.p.card))) {
        if (!s.device) return;
        gr_ = std::make_unique<GraphRunner>(s.device);
        lm_ = std::make_unique<Lm>(s, *gr_, max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!lm_) throw std::runtime_error("moshi-s2s-streaming: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            FrameAligner & aligner = aligners_.at(size_t(item.slot));
            // The K/V needs no reset: a step reads only the positions this stream wrote.
            if (item.pos == 0) aligner.reset();
            if (item.phase == Phase::Decode) {
                out.push_back({item.id, {}, true});
                continue;
            }
            const std::vector<int32_t> & tokens = aligner.input(inputs[i].tokens);
            StagePayload frame;
            frame.tokens = aligner.commit(lm_->step(item.slot, aligner.position(), tokens));
            out.push_back({item.id, std::move(frame), false});
        }
        return out;
    }

private:
    std::vector<FrameAligner>    aligners_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Lm>          lm_;
};

// Each item is one aligned frame (text token + codes) -> its PCM and its text.
class MimiDecoderModelRunner : public ModelRunner {
public:
    MimiDecoderModelRunner(const Shared & s, int max_slots) : vocab_(s.pieces), n_q_(int(s.p.dep_q)) {
        if (!s.device) return;
        gr_    = std::make_unique<GraphRunner>(s.device);
        codec_ = std::make_unique<MimiCodec>(s, *gr_, MimiCodec::Side::Decoder, max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!codec_) throw std::runtime_error("moshi-s2s-streaming: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            if (item.pos == 0) codec_->reset_slot(item.slot);
            if (item.phase == Phase::Decode) {
                out.push_back({item.id, {}, true});
                continue;
            }
            const std::vector<int32_t> & tokens = inputs[i].tokens;
            if (int(tokens.size()) != 1 + n_q_) {
                throw std::logic_error("moshi-s2s-streaming: " + std::to_string(tokens.size()) + " tokens for one frame, expected " +
                                       std::to_string(1 + n_q_));
            }
            StagePayload frame;
            frame.text = vocab_.piece(tokens[0]);
            frame.pcm.resize(size_t(MimiParams::frame_samples));
            codec_->decode(item.slot, std::vector<int32_t>(tokens.begin() + 1, tokens.end()), frame.pcm.data());
            out.push_back({item.id, std::move(frame), false});
        }
        return out;
    }

private:
    Vocab                        vocab_;
    int                          n_q_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<MimiCodec>   codec_;
};

//
// model
//

class Moshi : public Model {
public:
    Moshi(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        s_.p      = load_params(ml);
        s_.pieces = ml.get_str_array(kTokens);
        check_supported(ml, s_.p, s_.pieces.size());
        if (device) {
            s_.lm     = LmWeights::declare(ml, s_.p);
            s_.mimi   = MimiWeights::declare(ml);
            weights_  = ml.load(device);
            s_.device = device;
        }
    }

    const char * arch() const override { return "moshi-s2s-streaming"; }
    Task         task() const override { return Task::S2S; }
    uint32_t     sample_rate() const override { return MimiParams::sample_rate; }

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = "LM " + std::to_string(p.n_layers) + " layers, dim " + std::to_string(p.dim) + ", context " +
                          std::to_string(p.context) + "; DepFormer " + std::to_string(p.dep_layers) + " layers, dim " +
                          std::to_string(p.dep_dim) + ", " + std::to_string(p.dep_q) + " codebooks; text vocab " +
                          std::to_string(p.text_card) + "; Mimi " + std::to_string(MimiParams::n_q) + " x " +
                          std::to_string(MimiParams::card) + " codes at 12.5 Hz; K/V " + std::to_string(p.kv_bytes() >> 20) +
                          " MiB per slot, " + std::to_string(kMaxSlots) + " slots; " + std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        SchedulerParams encoder; // units: PCM samples in, codes out
        encoder.chunk     = MimiParams::frame_samples;
        encoder.max_slots = kMaxSlots;
        SchedulerParams lm;      // units: user codes in, aligned tokens out
        lm.chunk     = s_.p.dep_q;
        lm.max_slots = kMaxSlots;
        SchedulerParams decoder; // units: aligned tokens in, PCM + text out
        decoder.chunk     = 1 + int64_t(s_.p.dep_q);
        decoder.max_slots = kMaxSlots;
        return {{
            {"mimi_encoder", SchedulerKind::Session, encoder, "lm"},
            {"lm", SchedulerKind::Session, lm, "mimi_decoder"},
            {"mimi_decoder", SchedulerKind::Session, decoder, ""},
        }};
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        const int slots = stage.params.max_slots;
        if (stage.name == "mimi_encoder") return std::make_unique<MimiEncoderModelRunner>(s_, slots);
        if (stage.name == "lm") return std::make_unique<LmModelRunner>(s_, slots);
        if (stage.name == "mimi_decoder") return std::make_unique<MimiDecoderModelRunner>(s_, slots);
        throw std::invalid_argument("moshi-s2s-streaming has no stage " + stage.name);
    }

private:
    Shared                   s_;
    std::unique_ptr<Weights> weights_;
    size_t                   n_tensors_;
};

} // namespace
} // namespace moshi_s2s_streaming

std::unique_ptr<Model> load_moshi_s2s_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    return moshi_s2s_streaming::matches(ml) ? std::make_unique<moshi_s2s_streaming::Moshi>(ml, device) : nullptr;
}

} // namespace vwedjat
