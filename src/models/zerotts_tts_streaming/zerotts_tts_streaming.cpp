// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// ZeroTTS (zeroweight-ai/ZeroTTS on Hugging Face): Vietnamese zero-shot TTS, 48 kHz.
//
// Pipeline (the stages of sglang-omni's MOSS-TTS models):
//   preprocessing [simple]             text -> layers::ZeroTtsViNormalizer, split_segments, Tokenizer -> BPE ids, segment after segment
//   tts_engine    [omni]               BPE ids -> Backbone -> frames of 16 codes, one a step
//   vocoder       [streaming_vocoder]  frames -> MOSS audio tokenizer decoder -> PCM
//
// Checkpoint: one GGUF. zeroweight-ai/ZeroTTS-GGUF publishes the backbone (the keys and
// tensor names below) and its tokenizer; the voices are in zeroweight-ai/ZeroTTS, and the
// codec's weights in OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano.
// tools/convert/zerotts_to_gguf.py puts them all in the GGUF this model loads: the
// backbone's tensors as they are, and the keys under "ours" below.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <ggml-backend.h>

#include <algorithm>
#include <map>
#include <random>
#include <stdexcept>

namespace vwedjat {
namespace zerotts_tts_streaming {
namespace {

//
// hparams: GGUF only (the original release is ONNX graphs)
//

const Key kArch          {"general.architecture",       nullptr};
// the backbone, as zeroweight-ai/ZeroTTS-GGUF writes it
const Key kDModel        {"zerotts.d_model",            nullptr};
const Key kHeads         {"zerotts.n_heads",            nullptr};
const Key kLayers        {"zerotts.n_layers",           nullptr};
const Key kFf            {"zerotts.d_ff",               nullptr};
const Key kLocalLayers   {"zerotts.local_n_layers",     nullptr};
const Key kLocalHeads    {"zerotts.local_n_heads",      nullptr};
const Key kLocalFf       {"zerotts.local_d_ff",         nullptr};
const Key kDepth         {"zerotts.n_depth",            nullptr};
const Key kCodebooks     {"zerotts.num_codebooks",      nullptr};
const Key kCodebookSize  {"zerotts.codebook_size",      nullptr};
const Key kVocab         {"zerotts.vocab_size",         nullptr};
const Key kVoiceQueries  {"zerotts.n_voice_queries",    nullptr};
const Key kCrossQkNorm   {"zerotts.cross_qk_norm",      nullptr};
const Key kRopeTheta     {"zerotts.rope_theta",         nullptr};
const Key kLayerNormEps  {"zerotts.layer_norm_eps",     nullptr};
const Key kQkNormEps     {"zerotts.qk_norm_eps",        nullptr};
// ours: the codec ("zerotts.codec.*", layers/codec/moss; tensors "codec.*"), the voices
// (tensors "voices.<name>", {d_model, n_voice_queries}), the frame the codec decodes to
// silence (tensor "silence_frame") and the repo's tokenizer.json as it is
const Key kCodecRate     {"zerotts.codec.sample_rate",  nullptr};
const Key kVoices        {"zerotts.voices",             nullptr};
const Key kTokenizerJson {"tokenizer.huggingface.json", nullptr};

bool matches(const ModelLoader & ml) {
    return ml.format() == Format::GGUF && ml.get_str(kArch, "") == "zerotts";
}

// A segment ends on the frame the control channel draws <eoa> with: its codes come from
// the same hidden state and are the model's own trailing silence.
constexpr int kMinFrames = 4; // <eoa> may not be drawn before
// Frames of the codec's silence after a segment that another follows: a breath between
// two sentences, and the codec's causal decoder does not run one into the next.
constexpr int kSilenceFrames = 4;

} // namespace

void check_stages_fit(const std::vector<StageMemory> & stages, size_t free_bytes, const std::string & device) {
    // "813 MiB", "19.8 GiB": the units of the device's own tools
    auto size = [](size_t bytes) {
        const size_t mib = (bytes + (size_t(1) << 19)) >> 20;
        if (mib < 1024) return std::to_string(mib) + " MiB";
        const size_t tenths = (bytes + (size_t(1) << 30) / 20) / ((size_t(1) << 30) / 10); // of a GiB, rounded
        return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GiB";
    };
    size_t need = 0;
    std::string what;
    for (const StageMemory & st : stages) {
        need += st.bytes();
        what += (what.empty() ? "" : ", ") + std::to_string(st.slots) + " slots of " + st.stage + " " + size(st.bytes());
    }
    if (need <= free_bytes) return;

    // the most slots, the same in every stage, that fit: the need grows with them
    auto need_with = [&](int slots) {
        size_t bytes = 0;
        for (StageMemory st : stages) {
            st.slots = slots;
            bytes += st.bytes();
        }
        return bytes;
    };
    int fit = 0;
    for (int step = 1 << 20; step > 0; step /= 2) {
        if (need_with(fit + step) <= free_bytes) fit += step;
    }
    throw std::runtime_error(std::string(kName) + ": at its limits the model takes " + size(need) + " on " + device + " (" + what +
                             ") and " + size(free_bytes) + " are free: --tts.engine.max_slots " + std::to_string(fit) + " fits");
}

namespace {

//
// stage runners
//

// Whole requests: text in, the BPE ids of its segments out. The written forms are spoken
// out first (numbers, dates, acronyms), then the text is cut and tokenized.
class ZeroTtsPreprocessingModelRunner : public ModelRunner {
public:
    // null without weights: run_batch fails
    explicit ZeroTtsPreprocessingModelRunner(const Shared & s) : normalizer_(s.normalizer), tokenizer_(s.tokenizer) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!tokenizer_) throw std::runtime_error(std::string(kName) + ": the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload ids;
            // TODO: a request that turns the normalizer off, once stages read request.params
            ids.tokens = tokenizer_->tokenize(normalizer_->normalize(inputs[i].text));
            out.push_back({batch.items[i].id, std::move(ids), false});
        }
        return out;
    }

private:
    std::shared_ptr<const layers::ZeroTtsViNormalizer> normalizer_;
    std::shared_ptr<const Tokenizer>                   tokenizer_;
};

// Prefill items: BPE ids. Once the first segment's ids are all there, its text is encoded
// and its voice run, so that the scheduler's prefill budget counts that work. Decode
// items: one frame each, num_codebooks codes, the depth decoder run once and the global
// decoder stepped once for all the items of the batch. A segment after the first starts
// in the Decode step that follows the one before it: its slot's caches are in use until then.
class ZeroTtsTtsEngineModelRunner : public ModelRunner {
public:
    ZeroTtsTtsEngineModelRunner(const Shared & s, const SchedulerParams & params)
        : s_(s), state_(size_t(params.max_slots)), max_batch_(size_t(params.max_batch_size)) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_     = std::make_unique<GraphRunner>(s.device);
        backbone_ = std::make_unique<Backbone>(s, *gr_, params.max_slots, params.max_batch_size);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!backbone_) throw std::runtime_error(std::string(kName) + ": the model was loaded without weights");
        const Params & p = s_.p;
        std::vector<ModelRunnerOutput> out(batch.items.size());
        // The segments that start in this round, in one begin(): the first one of a request
        // once its prefill has its <eot>, a later one when the one before it has ended.
        std::vector<std::vector<int32_t>> texts(batch.items.size());
        std::vector<Backbone::Segment>    segments;
        std::vector<char>                 begun(batch.items.size(), 0); // the item's request starts a segment in this round
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            State & st = state_.at(size_t(item.slot));
            if (slots_.is_new(item.slot, item.id)) {
                st = State{};
                st.rng.state = std::random_device{}(); // TODO: the request's seed
            }
            out[i] = {item.id, {}, false};
            bool starts = false;
            if (item.phase == Phase::Prefill) {
                st.text.insert(st.text.end(), inputs[i].tokens.begin(), inputs[i].tokens.end());
                starts = !st.in_segment && st.next == 0 && next_segment(st, texts[i], /*whole =*/ true);
            } else if (!st.in_segment) {
                starts = next_segment(st, texts[i], /*whole =*/ false);
                if (!starts) out[i].finished = true; // no text at all
            }
            // TODO: the voice of the request ("voice"), once stages read request.params
            if (starts) segments.push_back({item.slot, &texts[i], nullptr, /*preset =*/ 0});
            begun[i] = starts;
        }
        backbone_->begin(segments);

        // The items that decode a frame: those of the requests that generate, and the prefill
        // item that began a request's first segment. begin() left the state that predicts
        // frame 0, and the request would wait a round for it: the frame comes with the
        // others of this round, as a prompt's first token comes with its prefill.
        std::vector<size_t> decoding;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            if (!state_[size_t(batch.items[i].slot)].in_segment) continue;
            if (batch.items[i].phase == Phase::Decode || begun[i]) decoding.push_back(i);
        }

        for (size_t first = 0; first < decoding.size(); first += max_batch_) {
            const size_t n = std::min(max_batch_, decoding.size() - first);
            std::vector<Backbone::FrameItem> frames(n);
            std::vector<std::vector<float>> audio_u(n, std::vector<float>(p.num_codebooks));
            for (size_t j = 0; j < n; ++j) {
                const size_t i = decoding[first + j];
                State & st = state_[size_t(batch.items[i].slot)];
                out[i].data.tokens.resize(p.num_codebooks);
                frames[j].slot       = batch.items[i].slot;
                frames[j].forbid_eoa = st.t < kMinFrames;
                frames[j].ctrl_u     = st.rng.next();
                for (float & u : audio_u[j]) u = st.rng.next();
                frames[j].audio_u = audio_u[j].data();
                frames[j].codes   = out[i].data.tokens.data();
            }
            backbone_->frames(frames, Sampling{});
            std::vector<Backbone::StepItem> steps; // the requests that go on: their frames fed back in one step
            for (size_t j = 0; j < n; ++j) {
                const size_t i = decoding[first + j];
                State & st = state_[size_t(batch.items[i].slot)];
                std::vector<int32_t> & codes = out[i].data.tokens;
                if (!frames[j].eoa && uint32_t(st.t) + 1 < p.max_frames) {
                    steps.push_back({batch.items[i].slot, codes.data()});
                    ++st.t;
                    continue;
                }
                st.in_segment = false;
                out[i].finished = st.next >= st.text.size();
            }
            backbone_->advance(steps);
            // after the step, which reads the frames where they are
            for (size_t j = 0; j < n; ++j) {
                const size_t i = decoding[first + j];
                const State & st = state_[size_t(batch.items[i].slot)];
                if (st.in_segment || out[i].finished) continue;
                std::vector<int32_t> & codes = out[i].data.tokens;
                for (int k = 0; k < kSilenceFrames; ++k) codes.insert(codes.end(), s_.silence_frame.begin(), s_.silence_frame.end());
            }
        }
        return out;
    }

private:
    struct State {
        std::vector<int32_t> text;         // the ids of every segment
        size_t               next = 0;     // where the next segment starts in `text`
        bool                 in_segment = false;
        int                  t = 0;        // frame of the segment
        Rng                  rng{0};
    };

    // The ids of the request's next segment, up to and including its <eot>, for the backbone
    // to begin; false when there is none. `whole`: only a segment that has its <eot>, as
    // the text may still be coming in.
    static bool next_segment(State & st, std::vector<int32_t> & ids, bool whole) {
        const auto first = st.text.begin() + std::ptrdiff_t(st.next);
        auto last = std::find(first, st.text.end(), kEot);
        if (last != st.text.end()) ++last;
        else if (whole) return false;
        if (first == last) return false;
        ids.assign(first, last);
        st.next       = size_t(last - st.text.begin());
        st.in_segment = true;
        st.t          = 0;
        return true;
    }

    const Shared &               s_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Backbone>    backbone_;
    std::vector<State>           state_;
    size_t                       max_batch_;
    SlotRequests                 slots_;
};

// Whole frames in, PCM out; item.slot holds the codec's attention context.
class ZeroTtsVocoderModelRunner : public ModelRunner {
public:
    ZeroTtsVocoderModelRunner(const Shared & s, const SchedulerParams & params) : s_(s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_    = std::make_unique<GraphRunner>(s.device);
        codec_ = std::make_unique<layers::MossCodecDecoder>(s.codec, s.codec_weights, *gr_, params.max_slots, chunk_frames(s, params));
    }

    // the scheduler's largest chunk, in frames
    static int chunk_frames(const Shared & s, const SchedulerParams & params) {
        return int(std::max(params.chunk, params.first_chunk) / s.p.num_codebooks);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!codec_) throw std::runtime_error(std::string(kName) + ": the model was loaded without weights");
        // the chunks of the batch in one call of the codec, which costs more than the frames it decodes
        std::vector<layers::MossCodecDecoder::Chunk> chunks;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            if (inputs[i].tokens.size() % s_.p.num_codebooks != 0) {
                throw std::logic_error(std::string(kName) + ": " + std::to_string(inputs[i].tokens.size()) +
                                       " codes, not frames of " + std::to_string(s_.p.num_codebooks));
            }
            if (slots_.is_new(item.slot, item.id)) codec_->reset_slot(item.slot);
            chunks.push_back({item.slot, &inputs[i].tokens});
        }
        std::vector<std::vector<float>> pcm = codec_->decode(chunks);
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload audio;
            audio.pcm = std::move(pcm[i]);
            out.push_back({batch.items[i].id, std::move(audio), false});
        }
        return out;
    }

private:
    const Shared &                            s_;
    std::unique_ptr<GraphRunner>              gr_;
    std::unique_ptr<layers::MossCodecDecoder> codec_;
    SlotRequests                              slots_;
};

//
// schedulers
//

class ZeroTtsPreprocessingSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "zerotts_preprocessing_simple_scheduler"; }
};

class ZeroTtsTtsEngineOmniScheduler : public OmniScheduler {
public:
    using OmniScheduler::OmniScheduler;
    const char * name() const override { return "zerotts_tts_engine_omni_scheduler"; }
};

// The first chunk is first_chunk codes, and each chunk after it as long as all the ones
// before together, up to params.chunk: one frame, then 2, 4, 8, 16. A call of the codec
// costs more than the frames it decodes, so the chunks grow once audio is playing.
class ZeroTtsVocoderStreamingVocoderScheduler : public StreamingVocoderScheduler {
public:
    using StreamingVocoderScheduler::StreamingVocoderScheduler;
    const char * name() const override { return "zerotts_vocoder_streaming_vocoder_scheduler"; }

protected:
    int64_t chunk_of(const Request & r) const override {
        return std::min(params().chunk, r.n_past + params().first_chunk);
    }
};

//
// model
//

class ZeroTts : public Model {
public:
    ZeroTts(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        load(ml, device, s_, weights_);
    }

    const char * arch() const override { return kName; }
    Task         task() const override { return Task::TTS; }
    uint32_t     sample_rate() const override { return s_.codec.sample_rate; }
    ModelCapabilities capabilities() const override { return {false, false, true}; } // transcription, realtime, speech

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = "text encoder and decoder " + std::to_string(p.n_layers) + " layers, d_model " +
                          std::to_string(p.d_model) + "; depth decoder " + std::to_string(p.local_n_layers) + " layers; " +
                          std::to_string(p.num_codebooks) + " codebooks of " + std::to_string(p.codebook_size) + "; " +
                          std::to_string(n_tensors_) + " tensors";
        if (s_.has_codec) {
            out += "; codec " + std::to_string(s_.codec.stages.size()) + " stages, " + std::to_string(s_.codec.sample_rate) +
                   " Hz, " + std::to_string(s_.codec.samples_per_frame) + " samples a frame";
        } else {
            out += "; the backbone only: no tokenizer, voices or codec";
        }
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        const int64_t K = s_.p.num_codebooks;

        SchedulerParams pre;        // units: text bytes in, BPE ids out

        // 8 requests at once, each several times faster than real time on a mid-range GPU;
        // --tts.engine.max_slots and max_batch_size raise both where the device has the
        // speed for more. A request beyond the slots waits for one, without audio.
        SchedulerParams tts;        // units: BPE ids in, codes out
        tts.max_slots      = 8;     // a slot's caches are some 80 MB on the device once it has run
        tts.max_batch_size = 8;     // as many: the scheduler takes the decoding requests in arrival
                                    // order, and with fewer the later ones would wait

        SchedulerParams voc;        // units: codes in, PCM samples out
        voc.first_chunk = K;        // audio after the first frame
        voc.chunk       = 16 * K;   // the vocoder's scheduler doubles the chunks up to this

        return {{
            {"preprocessing", SchedulerKind::Simple,           pre, "tts_engine"},
            {"tts_engine",    SchedulerKind::Omni,             tts, "vocoder"},
            {"vocoder",       SchedulerKind::StreamingVocoder, voc, ""},
        }};
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<ZeroTtsPreprocessingSimpleScheduler>(stage.params);
        if (stage.name == "tts_engine")    return std::make_unique<ZeroTtsTtsEngineOmniScheduler>(stage.params);
        if (stage.name == "vocoder")       return std::make_unique<ZeroTtsVocoderStreamingVocoderScheduler>(stage.params);
        throw std::invalid_argument(std::string(kName) + " has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<ZeroTtsPreprocessingModelRunner>(s_);
        const SchedulerParams & limits = stage.params;
        if (stage.name == "tts_engine") {
            check_memory({stage.name, limits.max_slots, limits.max_batch_size, Backbone::slot_bytes(s_.p), 0});
            return std::make_unique<ZeroTtsTtsEngineModelRunner>(s_, stage.params);
        }
        if (stage.name == "vocoder") {
            const int frames = ZeroTtsVocoderModelRunner::chunk_frames(s_, stage.params);
            check_memory({stage.name, limits.max_slots, limits.max_batch_size, layers::MossCodecDecoder::slot_bytes(s_.codec, frames),
                          layers::MossCodecDecoder::chunk_bytes(s_.codec, frames)});
            return std::make_unique<ZeroTtsVocoderModelRunner>(s_, stage.params);
        }
        throw std::invalid_argument(std::string(kName) + " has no stage " + stage.name);
    }

private:
    // The limits of the two stages that keep state on the device against its free memory,
    // once both are known: before the second is built with limits the device cannot hold
    // at full load. The weights are on the device already; the graphs' own buffers, a few
    // hundred MiB, are not counted.
    void check_memory(const StageMemory & stage) const {
        if (!s_.device) return; // loaded without weights: nothing runs
        stage_memory_[stage.stage] = stage;
        if (stage_memory_.size() < 2) return;
        std::vector<StageMemory> stages;
        for (const auto & entry : stage_memory_) stages.push_back(entry.second);
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(s_.device, &free, &total);
        if (total == 0) return; // the device does not say
        check_stages_fit(stages, free, ggml_backend_dev_name(s_.device));
    }

    Shared                   s_;
    std::unique_ptr<Weights> weights_;
    size_t                   n_tensors_;
    mutable std::map<std::string, StageMemory> stage_memory_; // by stage, as create_model_runner() saw it last
};

} // namespace

namespace {

std::runtime_error bad(const ModelLoader & ml, const std::string & why) {
    return std::runtime_error(std::string(kName) + ": " + ml.path() + ": " + why);
}

} // namespace

Params load_params(const ModelLoader & ml) {
    Params p;
    p.d_model         = ml.get_u32(kDModel);
    p.n_heads         = ml.get_u32(kHeads);
    p.n_layers        = ml.get_u32(kLayers);
    p.d_ff            = ml.get_u32(kFf);
    p.local_n_layers  = ml.get_u32(kLocalLayers);
    p.local_n_heads   = ml.get_u32(kLocalHeads);
    p.local_d_ff      = ml.get_u32(kLocalFf);
    p.n_depth         = ml.get_u32(kDepth);
    p.num_codebooks   = ml.get_u32(kCodebooks);
    p.codebook_size   = ml.get_u32(kCodebookSize);
    p.vocab_size      = ml.get_u32(kVocab);
    p.n_voice_queries = ml.get_u32(kVoiceQueries);
    p.cross_qk_norm   = ml.get_bool(kCrossQkNorm, false);
    p.rope_theta      = ml.get_f32(kRopeTheta, 10000.0f);
    p.layer_norm_eps  = ml.get_f32(kLayerNormEps, 1e-5f);
    p.qk_norm_eps     = ml.get_f32(kQkNormEps, 1e-6f);

    auto refuse = [&](const std::string & what) { throw bad(ml, what); };
    if (p.d_model == 0 || p.n_heads == 0 || p.local_n_heads == 0 || p.n_layers == 0 || p.local_n_layers == 0 ||
        p.codebook_size < 2 || p.n_voice_queries == 0) {
        refuse("invalid hparams");
    }
    if (p.d_model % p.n_heads != 0 || p.d_model % p.local_n_heads != 0) {
        refuse("d_model " + std::to_string(p.d_model) + " is not a multiple of n_heads " + std::to_string(p.n_heads) +
               " and local_n_heads " + std::to_string(p.local_n_heads));
    }
    if (p.n_depth != p.num_codebooks + 1) {
        refuse("n_depth " + std::to_string(p.n_depth) + " is not num_codebooks " + std::to_string(p.num_codebooks) + " + 1");
    }
    if (uint32_t(kEoa) >= p.vocab_size) refuse("a vocabulary of " + std::to_string(p.vocab_size) + " has no <eoa>");
    return p;
}

void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.p = load_params(ml);
    const Params & p = s.p;
    s.has_codec = ml.get_u32(kCodecRate, 0) != 0;
    if (s.has_codec) {
        s.codec = layers::MossCodecParams::load(ml, "zerotts.", p.num_codebooks);
        if (s.codec.codebook_size != p.codebook_size) {
            throw bad(ml, "the codec's codebooks have " + std::to_string(s.codec.codebook_size) + " codes, the backbone draws from " +
                              std::to_string(p.codebook_size));
        }
    }
    if (!device) return;
    if (!s.has_codec) {
        throw bad(ml, std::string("this GGUF holds the ZeroTTS backbone only (no '") + kCodecRate.gguf +
                          "'): tools/convert/zerotts_to_gguf.py adds the tokenizer, the voices and the codec");
    }
    s.normalizer = std::make_shared<const layers::ZeroTtsViNormalizer>();
    try {
        s.tokenizer = std::make_shared<const Tokenizer>(ml.get_str(kTokenizerJson));
    } catch (const std::runtime_error & e) { // a tokenizer the Tokenizer does not implement
        throw bad(ml, std::string("'") + kTokenizerJson.gguf + "': " + e.what());
    }
    s.backbone      = BackboneWeights::declare(ml, p);
    s.codec_weights = layers::MossCodecWeights::declare(ml, s.codec);
    for (const std::string & name : ml.get_str_array(kVoices)) {
        s.voices.push_back({name, ml.read_host("voices." + name, {p.d_model, p.n_voice_queries})});
    }
    if (s.voices.empty()) throw bad(ml, std::string("'") + kVoices.gguf + "' names no voice");
    for (float code : ml.read_host("silence_frame", {p.num_codebooks})) {
        if (code < 0 || code >= float(p.codebook_size)) {
            throw bad(ml, "tensor 'silence_frame': code " + std::to_string(code) + " outside the codebook of " +
                              std::to_string(p.codebook_size));
        }
        s.silence_frame.push_back(int32_t(code));
    }
    weights  = ml.load(device);
    s.device = device;
}

} // namespace zerotts_tts_streaming

std::unique_ptr<Model> load_zerotts_tts_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    return zerotts_tts_streaming::matches(ml) ? std::make_unique<zerotts_tts_streaming::ZeroTts>(ml, device) : nullptr;
}

} // namespace vwedjat
