// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// Moshi, full-duplex speech-to-speech (kyutai/moshiko-pytorch-bf16, moshika-*): the
// user's audio goes in as it is spoken, the assistant's audio and text come out at the
// same 12.5 Hz frame rate. Tokens are sampled as Moshi's LMGen does (Sampling).
//
// Pipeline:
//   mimi_encoder [session]  PCM 24 kHz, 1920 samples per frame -> 8 user codes
//   lm           [session]  8 user codes -> text token + 8 assistant codes of the frame before
//   mimi_decoder [session]  text token + 8 codes -> 1920 samples + the token's text
//
// The LM's input at each step depends on its own output at the step before (FrameAligner),
// which stays inside the lm stage; it runs the Temporal Transformer, the DepFormer and the
// sampling of a frame as one graph.
//
// Checkpoints:
//   - one GGUF holding the LM, the Mimi codec and the text vocabulary, as
//     tools/convert/moshi_to_gguf.py writes it. Its keys and tensor names below are that
//     converter's contract.
//   - kyutai's files as they are, in one folder: the LM's and Mimi's safetensors and the
//     SentencePiece model, with a config.json of the LM's arguments (kyutai's format,
//     plus "model_type": "moshi"; kyutai's repos have none).

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "scheduling/chunked_session.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>

namespace vwedjat {
namespace moshi_s2s_streaming {

namespace fs = std::filesystem;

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
    for (int32_t code : user) {
        if (code < 0 || code >= audio_init_) {
            throw std::runtime_error("Moshi user code " + std::to_string(code) + " outside 0 .. " +
                                     std::to_string(audio_init_ - 1));
        }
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

//
// hparams
//

namespace {

const Key kArch          {"general.architecture",          "model_type"};
const Key kDim           {"moshi.dim",                     "dim"};
const Key kTextCard      {"moshi.text_card",               "text_card"};
const Key kCard          {"moshi.card",                    "card"};
const Key kNq            {"moshi.n_q",                     "n_q"};
const Key kDepQ          {"moshi.dep_q",                   "dep_q"};
const Key kLayers        {"moshi.num_layers",              "num_layers"};
const Key kHeads         {"moshi.num_heads",               "num_heads"};
const Key kContext       {"moshi.context",                 "context"};
const Key kFfnDim        {"moshi.ffn_dim",                 nullptr};
const Key kDepDim        {"moshi.depformer_dim",           "depformer_dim"};
const Key kDepLayers     {"moshi.depformer_num_layers",    "depformer_num_layers"};
const Key kDepHeads      {"moshi.depformer_num_heads",     "depformer_num_heads"};
const Key kDepFfnDim     {"moshi.depformer_ffn_dim",       nullptr};
const Key kAcousticDelay {"moshi.acoustic_delay",          nullptr};
const Key kMimiVersion   {"mimi.version",                  nullptr};
const Key kTokens        {"tokenizer.ggml.tokens",         nullptr};

// kyutai's config.json only: the LM's keyword arguments, and the files beside it
const Key kHiddenScale   {nullptr, "hidden_scale"};
const Key kDepFeedFwd    {nullptr, "depformer_dim_feedforward"};
const Key kGating        {nullptr, "gating"};
const Key kDepGating     {nullptr, "depformer_gating"};
const Key kNorm          {nullptr, "norm"};
const Key kPosEmb        {nullptr, "positional_embedding"};
const Key kDepPosEmb     {nullptr, "depformer_pos_emb"};
const Key kCausal        {nullptr, "causal"};
const Key kMaxPeriod     {nullptr, "max_period"};
const Key kPerStep       {nullptr, "depformer_weights_per_step"};
const Key kMultiLinear   {nullptr, "depformer_multi_linear"};
const Key kTextPadding   {nullptr, "existing_text_padding_id"};
const Key kTokenizerName {nullptr, "tokenizer_name"};

const char * const kTokenizerFile = "tokenizer_spm_32k_3.model"; // kyutai's default

bool matches(const ModelLoader & ml) {
    if (ml.format() == Format::GGUF) return ml.get_str(kArch, "") == "moshi";
    // transformers' port of Moshi has the same model_type, with other keys and weights
    return ml.get_str(kArch, "") == "moshi" && ml.get_u32(kDepQ, 0) != 0;
}

void refuse(const ModelLoader & ml, const std::string & why) {
    throw std::runtime_error("moshi-s2s-streaming: " + ml.path() + ": " + why);
}

void expect(const ModelLoader & ml, Key key, const std::string & value, const std::string & expected) {
    if (value != expected) refuse(ml, std::string("config ") + key.hf + " is " + value + ", only " + expected + " is supported");
}

// The gated feed-forward's hidden size, as moshi's ActivationGating computes it.
uint32_t gating_hidden(uint32_t dim, uint32_t feed_forward) {
    return feed_forward == 4 * dim ? 21 * dim / 8 : 2 * feed_forward / 3;
}

// The hparams of kyutai's config.json that have no GGUF key: refused unless they are
// those of the models the converter accepts (check_config in moshi_to_gguf.py).
void load_kyutai_params(const ModelLoader & ml, Params & p) {
    expect(ml, kGating, ml.get_str(kGating), "silu");
    expect(ml, kDepGating, ml.get_str(kDepGating), "silu");
    expect(ml, kPosEmb, ml.get_str(kPosEmb), "rope");
    expect(ml, kDepPosEmb, ml.get_str(kDepPosEmb), "none");
    const std::string norm = ml.get_str(kNorm);
    if (norm.rfind("rms_norm", 0) != 0) refuse(ml, "config norm is " + norm + ", only rms_norm is supported");
    expect(ml, kCausal, ml.get_bool(kCausal) ? "true" : "false", "true");
    expect(ml, kPerStep, ml.get_bool(kPerStep) ? "true" : "false", "true");
    expect(ml, kMultiLinear, ml.get_bool(kMultiLinear) ? "true" : "false", "true");
    const float max_period = ml.get_f32(kMaxPeriod);
    if (max_period != 10000.0f) refuse(ml, "config max_period is " + std::to_string(max_period) + ", only 10000 is supported");
    expect(ml, kTextPadding, std::to_string(ml.get_u32(kTextPadding, 3)), "3");

    p.ffn_dim     = gating_hidden(p.dim, uint32_t(ml.get_f32(kHiddenScale) * float(p.dim)));
    p.dep_ffn_dim = gating_hidden(p.dep_dim, ml.get_u32(kDepFeedFwd));

    if (p.dep_q == 0) refuse(ml, "config dep_q is 0");
    // delays: text 0, then per audio stream 0 for codebook 0 and the acoustic delay for the rest
    std::vector<uint32_t> delays;
    for (uint32_t i = 0;; ++i) {
        const std::string name = "delays." + std::to_string(i);
        const uint32_t d = ml.get_u32(Key{nullptr, name.c_str()}, UINT32_MAX);
        if (d == UINT32_MAX) break;
        delays.push_back(d);
    }
    if (delays.size() != size_t(p.n_inputs())) {
        refuse(ml, "config delays has " + std::to_string(delays.size()) + " entries, n_q " + std::to_string(p.n_q) +
                       " needs " + std::to_string(p.n_inputs()));
    }
    p.acoustic_delay = p.n_q > 1 ? delays[2] : 0;
    for (size_t i = 0; i < delays.size(); ++i) {
        const uint32_t expected = i == 0 || (i - 1) % p.dep_q == 0 ? 0 : p.acoustic_delay;
        if (delays[i] != expected) {
            refuse(ml, "config delays." + std::to_string(i) + " is " + std::to_string(delays[i]) + ", expected " +
                           std::to_string(expected));
        }
    }
}

} // namespace

Params load_params(const ModelLoader & ml) {
    // An LM-only GGUF (no Mimi, no vocabulary) has the same architecture name.
    if (ml.format() == Format::GGUF && ml.get_u32(kMimiVersion, 0) == 0) {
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
    p.dep_dim        = ml.get_u32(kDepDim);
    p.dep_layers     = ml.get_u32(kDepLayers);
    p.dep_heads      = ml.get_u32(kDepHeads);
    if (ml.format() == Format::GGUF) {
        p.ffn_dim        = ml.get_u32(kFfnDim);
        p.dep_ffn_dim    = ml.get_u32(kDepFfnDim);
        p.acoustic_delay = ml.get_u32(kAcousticDelay);
    } else {
        load_kyutai_params(ml, p);
    }
    return p;
}

std::vector<std::string> read_sentencepiece_pieces(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("moshi-s2s-streaming: cannot open the tokenizer " + path);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    // protobuf: a ModelProto whose field 1 repeats SentencePiece, whose field 1 is the piece
    auto bad = [&](size_t at, const std::string & what) {
        throw std::runtime_error("moshi-s2s-streaming: " + path + ": not a SentencePiece model (" + what + " at byte " +
                                 std::to_string(at) + " of " + std::to_string(bytes.size()) + ")");
    };
    auto varint = [&](size_t & i, size_t end) {
        uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (i >= end) bad(i, "a truncated varint");
            const uint8_t b = uint8_t(bytes[i++]);
            v |= uint64_t(b & 0x7f) << shift;
            if (!(b & 0x80)) return v;
        }
        bad(i, "a varint of more than 10 bytes");
        return v;
    };
    // the field at i, which ends by end: its number, and for a length-delimited one its bytes
    struct Field { uint64_t number; bool delimited; size_t begin, end; };
    auto field = [&](size_t & i, size_t end) {
        const size_t at = i;
        const uint64_t tag = varint(i, end);
        Field f{tag >> 3, (tag & 7) == 2, i, i};
        switch (tag & 7) {
        case 0: varint(i, end); break;
        case 1: i += 8; break;
        case 5: i += 4; break;
        case 2: {
            const uint64_t n = varint(i, end);
            if (n > end - i) bad(at, "a field of " + std::to_string(n) + " bytes past the end");
            f.begin = i;
            i += size_t(n);
            f.end = i;
            break;
        }
        default: bad(at, "wire type " + std::to_string(tag & 7));
        }
        if (i > end) bad(at, "a truncated field");
        return f;
    };

    std::vector<std::string> pieces;
    for (size_t i = 0; i < bytes.size();) {
        const Field sp = field(i, bytes.size());
        if (sp.number != 1) continue;
        if (!sp.delimited) bad(sp.begin, "a SentencePiece that is not a message");
        std::optional<std::string> piece;
        for (size_t j = sp.begin; j < sp.end;) {
            const Field f = field(j, sp.end);
            if (f.number == 1 && f.delimited) piece = bytes.substr(f.begin, f.end - f.begin);
        }
        if (!piece) bad(sp.begin, "a SentencePiece without a piece");
        pieces.push_back(std::move(*piece));
    }
    if (pieces.empty()) bad(0, "no pieces");
    return pieces;
}

std::vector<std::string> load_pieces(const ModelLoader & ml) {
    if (ml.format() == Format::GGUF) return ml.get_str_array(kTokens);
    const fs::path dir = fs::is_directory(ml.path()) ? fs::path(ml.path()) : fs::path(ml.path()).parent_path();
    return read_sentencepiece_pieces((dir / ml.get_str(kTokenizerName, kTokenizerFile)).string());
}

namespace {

// Each slot of the lm stage holds Params::kv_bytes() of K/V (3000 MiB for Moshi 7B).
constexpr int kMaxSlots = 2;

// Every stream starts its draws from this seed: the same input gives the same output.
// TODO: a seed per request, once request params reach the stages.
constexpr uint64_t kSeed = 299792458;

// Variants this code does not implement: refused, rather than loaded and computing garbage.
void check_supported(const ModelLoader & ml, const Params & p, size_t n_pieces) {
    using M = MimiParams;
    if (ml.format() == Format::GGUF) {
        const uint32_t version = ml.get_u32(kMimiVersion);
        if (version != 1) refuse(ml, "mimi.version " + std::to_string(version) + ", only 1 is supported");
    }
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
class MoshiMimiEncoderModelRunner : public ModelRunner {
public:
    MoshiMimiEncoderModelRunner(const Shared & s, int max_slots) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_    = std::make_unique<GraphRunner>(s.device);
        codec_ = std::make_unique<MimiCodec>(s, *gr_, MimiCodec::Side::Encoder, max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!codec_) throw std::runtime_error("moshi-s2s-streaming: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        std::vector<size_t> indices;
        std::vector<int> slots;
        std::vector<float> samples;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            out.push_back({item.id, {}, item.phase == Phase::Decode});
            if (out.back().finished) continue;
            if (slots_.is_new(item.slot, item.id)) codec_->reset_slot(item.slot);
            const std::vector<float> & pcm = inputs[i].pcm;
            if (int64_t(pcm.size()) > MimiParams::frame_samples) {
                throw std::logic_error("moshi-s2s-streaming: " + std::to_string(pcm.size()) + " samples for one Mimi frame");
            }
            if (int64_t(pcm.size()) < MimiParams::frame_samples) continue;
            slots.push_back(item.slot);
            indices.push_back(i);
            samples.insert(samples.end(), pcm.begin(), pcm.end());
        }
        if (slots.empty()) return out;
        const auto codes = codec_->encode(slots, samples.data());
        for (size_t b = 0; b < slots.size(); ++b) {
            const auto first = codes.begin() + b * MimiParams::n_q;
            out[indices[b]].data.tokens.assign(first, first + MimiParams::n_q);
        }
        return out;
    }

private:
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<MimiCodec>   codec_;
    SlotRequests                 slots_;
};

// Each item is one frame of user codes -> nothing at a stream's first step, then the
// aligned output frame before it.
class MoshiLmModelRunner : public ModelRunner {
public:
    MoshiLmModelRunner(const Shared & s, int max_slots)
        : aligners_(size_t(max_slots), FrameAligner(int(s.p.dep_q), int32_t(s.p.text_card), int32_t(s.p.card))),
          rngs_(size_t(max_slots)) {
        if (!s.device) return;
        gr_ = std::make_unique<GraphRunner>(s.device);
        lm_ = std::make_unique<Lm>(s, *gr_, max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!lm_) throw std::runtime_error("moshi-s2s-streaming: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        std::vector<size_t> indices;
        std::vector<Lm::Input> rows;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            out.push_back({item.id, {}, item.phase == Phase::Decode});
            if (out.back().finished) continue;
            FrameAligner & aligner = aligners_.at(size_t(item.slot));
            // The K/V needs no reset: a step reads only the positions this stream wrote.
            std::mt19937_64 & rng = rngs_.at(size_t(item.slot));
            if (slots_.is_new(item.slot, item.id)) {
                aligner.reset();
                rng.seed(kSeed);
            }
            indices.push_back(i);
            rows.push_back({{item.slot, aligner.position()}, aligner.input(inputs[i].tokens), &rng});
        }
        const auto raw = lm_->step_batch(rows);
        for (size_t b = 0; b < rows.size(); ++b) {
            auto & aligner = aligners_[rows[b].row.slot];
            out[indices[b]].data.tokens = aligner.commit(raw[b]);
        }
        return out;
    }

private:
    std::vector<FrameAligner>    aligners_;
    std::vector<std::mt19937_64> rngs_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Lm>          lm_;
    SlotRequests                 slots_;
};

// Each item is one aligned frame (text token + codes) -> its PCM and its text.
class MoshiMimiDecoderModelRunner : public ModelRunner {
public:
    MoshiMimiDecoderModelRunner(const Shared & s, int max_slots) : vocab_(s.pieces), n_q_(int(s.p.dep_q)) {
        if (!s.device) return;
        gr_    = std::make_unique<GraphRunner>(s.device);
        codec_ = std::make_unique<MimiCodec>(s, *gr_, MimiCodec::Side::Decoder, max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!codec_) throw std::runtime_error("moshi-s2s-streaming: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        std::vector<size_t> indices;
        std::vector<int> slots;
        std::vector<int32_t> codes;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            out.push_back({item.id, {}, item.phase == Phase::Decode});
            if (out.back().finished) continue;
            if (size_t(item.slot) >= frames_.size()) frames_.resize(size_t(item.slot) + 1, 0);
            int64_t & frames = frames_[size_t(item.slot)];
            if (slots_.is_new(item.slot, item.id)) {
                codec_->reset_slot(item.slot);
                frames = 0;
            }
            const std::vector<int32_t> & tokens = inputs[i].tokens;
            if (int(tokens.size()) != 1 + n_q_) {
                throw std::logic_error("moshi-s2s-streaming: " + std::to_string(tokens.size()) + " tokens for one frame, expected " +
                                       std::to_string(1 + n_q_));
            }
            slots.push_back(item.slot);
            indices.push_back(i);
            out[i].data.text = vocab_.piece(tokens[0]);
            // The LM's first step gives no frame, so output frame n comes from input frame
            // n + 1. The first input frame is only reported with the second.
            out[i].audio_done = (++frames + 1) * MimiParams::frame_samples;
            codes.insert(codes.end(), tokens.begin() + 1, tokens.end());
        }
        if (slots.empty()) return out;
        std::vector<float> samples(slots.size() * MimiParams::frame_samples);
        codec_->decode(slots, codes, samples.data());
        for (size_t b = 0; b < slots.size(); ++b) {
            const auto first = samples.begin() + b * MimiParams::frame_samples;
            out[indices[b]].data.pcm.assign(first, first + MimiParams::frame_samples);
        }
        return out;
    }

private:
    Vocab                        vocab_;
    int                          n_q_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<MimiCodec>   codec_;
    SlotRequests                 slots_;
    std::vector<int64_t>         frames_; // per slot: output frames of its stream decoded so far
};

//
// schedulers
//

// Every stage runs one frame of a stream a step: frame k + 1 needs the state frame k
// left in the slot. Frames of the same length share a batch, so a graph keeps its shape.
class MoshiFrameSessionScheduler : public SessionScheduler {
public:
    using SessionScheduler::SessionScheduler;

protected:
    bool    is_ready(const Request & r) const override { return chunked_session::is_ready(r, params().chunk); }
    int64_t step_units(const Request & r) const override { return chunked_session::step_units(r, params().chunk); }
    bool    fits(const ScheduleBatch & batch, const Request & r, int64_t n) const override {
        return chunked_session::same_length(batch, r, n) && SessionScheduler::fits(batch, r, n);
    }
};

class MoshiMimiEncoderSessionScheduler : public MoshiFrameSessionScheduler {
public:
    using MoshiFrameSessionScheduler::MoshiFrameSessionScheduler;
    const char * name() const override { return "moshi_mimi_encoder_session_scheduler"; }
};

class MoshiLmSessionScheduler : public MoshiFrameSessionScheduler {
public:
    using MoshiFrameSessionScheduler::MoshiFrameSessionScheduler;
    const char * name() const override { return "moshi_lm_session_scheduler"; }
};

class MoshiMimiDecoderSessionScheduler : public MoshiFrameSessionScheduler {
public:
    using MoshiFrameSessionScheduler::MoshiFrameSessionScheduler;
    const char * name() const override { return "moshi_mimi_decoder_session_scheduler"; }
};

//
// model
//

class Moshi : public Model {
public:
    Moshi(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        s_.p      = load_params(ml);
        s_.pieces = load_pieces(ml);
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
    ModelCapabilities capabilities() const override {
        return {Capability::RealtimeConversation};
    }

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = "LM " + std::to_string(p.n_layers) + " layers, dim " + std::to_string(p.dim) + ", context " +
                          std::to_string(p.context) + "; DepFormer " + std::to_string(p.dep_layers) + " layers, dim " +
                          std::to_string(p.dep_dim) + ", " + std::to_string(p.dep_q) + " codebooks; text vocab " +
                          std::to_string(p.text_card) + "; Mimi " + std::to_string(MimiParams::n_q) + " x " +
                          std::to_string(MimiParams::card) + " codes at 12.5 Hz; K/V " + std::to_string(p.kv_bytes() >> 20) +
                          " MiB per slot, " + std::to_string(kMaxSlots) + " slots; " + std::to_string(n_tensors_) + " tensors; " +
                          sampling();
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

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "mimi_encoder") return std::make_unique<MoshiMimiEncoderSessionScheduler>(stage.params);
        if (stage.name == "lm") return std::make_unique<MoshiLmSessionScheduler>(stage.params);
        if (stage.name == "mimi_decoder") return std::make_unique<MoshiMimiDecoderSessionScheduler>(stage.params);
        throw std::invalid_argument("moshi-s2s-streaming has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        const int slots = stage.params.max_slots;
        if (stage.name == "mimi_encoder") return std::make_unique<MoshiMimiEncoderModelRunner>(s_, slots);
        if (stage.name == "lm") return std::make_unique<MoshiLmModelRunner>(s_, slots);
        if (stage.name == "mimi_decoder") return std::make_unique<MoshiMimiDecoderModelRunner>(s_, slots);
        throw std::invalid_argument("moshi-s2s-streaming has no stage " + stage.name);
    }

    void set_sampling(const Sampling & sampling) { s_.sampling = sampling; }

private:
    std::string sampling() const {
        const Sampling & sm = s_.sampling;
        if (sm.greedy) return "greedy";
        char out[128];
        std::snprintf(out, sizeof(out), "sampling: text temperature %g top-k %d, audio temperature %g top-k %d",
                      double(sm.temp_text), sm.top_k_text, double(sm.temp_audio), sm.top_k_audio);
        return out;
    }

    Shared                   s_;
    std::unique_ptr<Weights> weights_;
    size_t                   n_tensors_;
};

} // namespace

void set_sampling(Model & model, const Sampling & sampling) {
    auto * moshi = dynamic_cast<Moshi *>(&model);
    if (!moshi) throw std::invalid_argument(std::string("set_sampling: ") + model.arch() + " is not moshi-s2s-streaming");
    moshi->set_sampling(sampling);
}

} // namespace moshi_s2s_streaming

std::unique_ptr<Model> load_moshi_s2s_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    return moshi_s2s_streaming::matches(ml) ? std::make_unique<moshi_s2s_streaming::Moshi>(ml, device) : nullptr;
}

} // namespace vwedjat
