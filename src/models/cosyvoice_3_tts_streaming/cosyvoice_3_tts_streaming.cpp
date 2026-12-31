// Fun-CosyVoice3 TTS (FunAudioLLM/Fun-CosyVoice3-0.5B-2512 on Hugging Face).
//
// Pipeline (same stages as sglang-omni's fun_cosyvoice3):
//   preprocessing [simple]         text -> Frontend -> LLM input (LlmInput)
//   tts_engine    [omni]           LLM input -> Llm -> speech tokens (autoregressive)
//   vocoder       [streaming_vocoder]  speech tokens -> Token2Wav: Flow (mel) -> HiFT -> PCM
//
// Checkpoints: no upstream export; tools/convert/cosyvoice3_convert.py writes both
// formats from the PyTorch release. The keys below and the tensor names in llm.cpp,
// flow.cpp and hift.cpp are what it must write.

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <ggml-backend.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace vwedjat {
namespace cosyvoice_3_tts_streaming {
namespace {

//
// hparams
//

//                      GGUF                                  config.json
const Key kArch        {"general.architecture",               "model_type"};
const Key kSampleRate  {"cosyvoice3.sample_rate",             "sample_rate"};
const Key kTokenRate   {"cosyvoice3.token_rate",              "token_rate"};
const Key kTokenMel    {"cosyvoice3.token_mel_ratio",         "token_mel_ratio"};
const Key kChunk       {"cosyvoice3.chunk_tokens",            "chunk_tokens"};

const Key kLayers      {"cosyvoice3.llm.n_layer",             "llm.n_layer"};
const Key kEmbd        {"cosyvoice3.llm.n_embd",              "llm.n_embd"};
const Key kHeads       {"cosyvoice3.llm.n_head",              "llm.n_head"};
const Key kKvHeads     {"cosyvoice3.llm.n_head_kv",           "llm.n_head_kv"};
const Key kFf          {"cosyvoice3.llm.n_ff",                "llm.n_ff"};
const Key kTextVocab   {"cosyvoice3.llm.n_text_vocab",        "llm.n_text_vocab"};
const Key kRopeTheta   {"cosyvoice3.llm.rope_theta",          "llm.rope_theta"};
const Key kRmsEps      {"cosyvoice3.llm.rms_norm_eps",        "llm.rms_norm_eps"};
const Key kSpeechVocab {"cosyvoice3.llm.speech_vocab_size",   "llm.speech_vocab_size"};
const Key kSpeechEmbd  {"cosyvoice3.llm.n_speech_embd",       "llm.n_speech_embd"};
const Key kSos         {"cosyvoice3.llm.sos_id",              "llm.sos_id"};
const Key kTask        {"cosyvoice3.llm.task_id",             "llm.task_id"};
const Key kEndOfPrompt {"cosyvoice3.llm.end_of_prompt_id",    "llm.end_of_prompt_id"};
const Key kMinRatio    {"cosyvoice3.llm.min_token_text_ratio", "llm.min_token_text_ratio"};
const Key kMaxRatio    {"cosyvoice3.llm.max_token_text_ratio", "llm.max_token_text_ratio"};

const Key kTopP        {"cosyvoice3.sampling.top_p",          "sampling.top_p"};
const Key kTopK        {"cosyvoice3.sampling.top_k",          "sampling.top_k"};
const Key kWinSize     {"cosyvoice3.sampling.win_size",       "sampling.win_size"};
const Key kTauR        {"cosyvoice3.sampling.tau_r",          "sampling.tau_r"};

const Key kMel         {"cosyvoice3.flow.n_mel",              "flow.n_mel"};
const Key kSpkDim      {"cosyvoice3.flow.spk_embed_dim",      "flow.spk_embed_dim"};
const Key kLookahead   {"cosyvoice3.flow.pre_lookahead_len",  "flow.pre_lookahead_len"};
const Key kLookaheadCh {"cosyvoice3.flow.pre_lookahead_channels", "flow.pre_lookahead_channels"};
const Key kDitDim      {"cosyvoice3.flow.dim",                "flow.dim"};
const Key kDitDepth    {"cosyvoice3.flow.depth",              "flow.depth"};
const Key kDitHeads    {"cosyvoice3.flow.n_head",             "flow.n_head"};
const Key kDitHeadDim  {"cosyvoice3.flow.head_dim",           "flow.head_dim"};
const Key kDitFfMult   {"cosyvoice3.flow.ff_mult",            "flow.ff_mult"};
const Key kTimesteps   {"cosyvoice3.flow.n_timesteps",        "flow.n_timesteps"};
const Key kCfgRate     {"cosyvoice3.flow.cfg_rate",           "flow.cfg_rate"};

const Key kHiftCh      {"cosyvoice3.hift.base_channels",      "hift.base_channels"};
const Key kHarmonics   {"cosyvoice3.hift.nb_harmonics",       "hift.nb_harmonics"};
const Key kFft         {"cosyvoice3.hift.n_fft",              "hift.n_fft"};
const Key kHop         {"cosyvoice3.hift.hop_len",            "hift.hop_len"};
const Key kF0Cond      {"cosyvoice3.hift.f0_cond_channels",   "hift.f0_cond_channels"};
const Key kLookRight   {"cosyvoice3.hift.conv_pre_look_right", "hift.conv_pre_look_right"};

// The architecture has three upsampling stages and three resblock kernels; the
// converter writes each list element as its own key: name.0, name.1, name.2.
const Key kUpRates[3]  = {{"cosyvoice3.hift.upsample_rates.0", "hift.upsample_rates.0"},
                          {"cosyvoice3.hift.upsample_rates.1", "hift.upsample_rates.1"},
                          {"cosyvoice3.hift.upsample_rates.2", "hift.upsample_rates.2"}};
const Key kUpKernels[3] = {{"cosyvoice3.hift.upsample_kernel_sizes.0", "hift.upsample_kernel_sizes.0"},
                           {"cosyvoice3.hift.upsample_kernel_sizes.1", "hift.upsample_kernel_sizes.1"},
                           {"cosyvoice3.hift.upsample_kernel_sizes.2", "hift.upsample_kernel_sizes.2"}};
const Key kResKernels[3] = {{"cosyvoice3.hift.resblock_kernel_sizes.0", "hift.resblock_kernel_sizes.0"},
                            {"cosyvoice3.hift.resblock_kernel_sizes.1", "hift.resblock_kernel_sizes.1"},
                            {"cosyvoice3.hift.resblock_kernel_sizes.2", "hift.resblock_kernel_sizes.2"}};
const Key kSrcKernels[3] = {{"cosyvoice3.hift.source_resblock_kernel_sizes.0", "hift.source_resblock_kernel_sizes.0"},
                            {"cosyvoice3.hift.source_resblock_kernel_sizes.1", "hift.source_resblock_kernel_sizes.1"},
                            {"cosyvoice3.hift.source_resblock_kernel_sizes.2", "hift.source_resblock_kernel_sizes.2"}};
const Key kUpRate3      {"cosyvoice3.hift.upsample_rates.3",  "hift.upsample_rates.3"};

// Text frontend: the tokenizer (frontend.json in the folder format, 150k entries) and the voices
const Key kTokens      {"cosyvoice3.tokenizer.tokens",        "frontend.json:tokens"};   // by id
const Key kMerges      {"cosyvoice3.tokenizer.merges",        "frontend.json:merges"};   // "a b", by rank
const Key kSpecials    {"cosyvoice3.tokenizer.specials",      "frontend.json:specials"}; // matched before BPE
const Key kSpeakers    {"cosyvoice3.speakers",                "speakers"};               // spk.<name>.* tensors

bool matches(const ModelLoader & ml) {
    return ml.get_str(kArch, "") == "cosyvoice3";
}

Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate     = ml.get_u32(kSampleRate);
    p.token_rate      = ml.get_u32(kTokenRate);
    p.token_mel_ratio = ml.get_u32(kTokenMel);
    p.chunk_tokens    = ml.get_u32(kChunk);

    p.n_layer              = ml.get_u32(kLayers);
    p.n_embd               = ml.get_u32(kEmbd);
    p.n_head               = ml.get_u32(kHeads);
    p.n_head_kv            = ml.get_u32(kKvHeads);
    p.n_ff                 = ml.get_u32(kFf);
    p.n_text_vocab         = ml.get_u32(kTextVocab);
    p.rope_theta           = ml.get_f32(kRopeTheta);
    p.rms_norm_eps         = ml.get_f32(kRmsEps);
    p.speech_vocab_size    = ml.get_u32(kSpeechVocab);
    p.n_speech_embd        = ml.get_u32(kSpeechEmbd);
    p.sos_id               = ml.get_u32(kSos);
    p.task_id              = ml.get_u32(kTask);
    p.end_of_prompt_id     = ml.get_u32(kEndOfPrompt);
    p.min_token_text_ratio = ml.get_f32(kMinRatio);
    p.max_token_text_ratio = ml.get_f32(kMaxRatio);

    p.top_p    = ml.get_f32(kTopP);
    p.top_k    = ml.get_u32(kTopK);
    p.win_size = ml.get_u32(kWinSize);
    p.tau_r    = ml.get_f32(kTauR);

    p.n_mel                  = ml.get_u32(kMel);
    p.spk_embed_dim          = ml.get_u32(kSpkDim);
    p.pre_lookahead_len      = ml.get_u32(kLookahead);
    p.pre_lookahead_channels = ml.get_u32(kLookaheadCh);
    p.dit_dim                = ml.get_u32(kDitDim);
    p.dit_depth              = ml.get_u32(kDitDepth);
    p.dit_n_head             = ml.get_u32(kDitHeads);
    p.dit_head_dim           = ml.get_u32(kDitHeadDim);
    p.dit_ff_mult            = ml.get_u32(kDitFfMult);
    p.n_timesteps            = ml.get_u32(kTimesteps);
    p.cfg_rate               = ml.get_f32(kCfgRate);

    p.hift_channels       = ml.get_u32(kHiftCh);
    p.nb_harmonics        = ml.get_u32(kHarmonics);
    p.n_fft               = ml.get_u32(kFft);
    p.hop_len             = ml.get_u32(kHop);
    p.f0_cond_channels    = ml.get_u32(kF0Cond);
    p.conv_pre_look_right = ml.get_u32(kLookRight);
    for (int i = 0; i < 3; ++i) {
        p.upsample_rates[i]        = ml.get_u32(kUpRates[i]);
        p.upsample_kernel_sizes[i] = ml.get_u32(kUpKernels[i]);
        p.resblock_kernel_sizes[i] = ml.get_u32(kResKernels[i]);
        p.source_kernel_sizes[i]   = ml.get_u32(kSrcKernels[i]);
    }
    return p;
}

// Refuses what the code does not implement, with the key and both values.
void check_supported(const ModelLoader & ml, const Params & p) {
    auto refuse = [&](const std::string & why) {
        throw std::runtime_error("cosyvoice-3-tts-streaming: " + ml.path() + ": " + why);
    };
    auto key = [&](const Key & k) { return std::string(ml.format() == Format::GGUF ? k.gguf : k.hf); };
    if (p.sample_rate == 0 || p.token_rate == 0) refuse(key(kSampleRate) + " and " + key(kTokenRate) + " must be > 0");
    if (p.n_head == 0 || p.n_embd % p.n_head != 0) {
        refuse(key(kEmbd) + " = " + std::to_string(p.n_embd) + " is not a multiple of " + key(kHeads) + " = " +
               std::to_string(p.n_head));
    }
    if (p.n_head_kv == 0 || p.n_head % p.n_head_kv != 0) {
        refuse(key(kHeads) + " = " + std::to_string(p.n_head) + " is not a multiple of " + key(kKvHeads) + " = " +
               std::to_string(p.n_head_kv));
    }
    // sos, eos, task_id, fill: rows past the speech tokens
    if (p.n_speech_embd < p.speech_vocab_size + 4) {
        refuse(key(kSpeechEmbd) + " = " + std::to_string(p.n_speech_embd) + ", expected at least " +
               key(kSpeechVocab) + " + 4 = " + std::to_string(p.speech_vocab_size + 4));
    }
    for (const auto & [k, v] : {std::pair{kSos, p.sos_id}, std::pair{kTask, p.task_id}}) {
        if (v < p.speech_vocab_size || v >= p.n_speech_embd) {
            refuse(key(k) + " = " + std::to_string(v) + ", expected a special row in [" +
                   std::to_string(p.speech_vocab_size) + ", " + std::to_string(p.n_speech_embd) + ")");
        }
    }
    if (p.end_of_prompt_id >= p.n_text_vocab) {
        refuse(key(kEndOfPrompt) + " = " + std::to_string(p.end_of_prompt_id) + ", expected < " +
               key(kTextVocab) + " = " + std::to_string(p.n_text_vocab));
    }
    if (p.top_k == 0 || p.win_size == 0) refuse(key(kTopK) + " and " + key(kWinSize) + " must be > 0");
    if (p.chunk_tokens == 0 || p.token_mel_ratio == 0) refuse(key(kChunk) + " and " + key(kTokenMel) + " must be > 0");
    if (ml.get_str_array(kSpeakers).empty()) {
        refuse(key(kSpeakers) + " is empty: the runtime has no speaker encoder, the converter must write a voice");
    }
    if (ml.get_u32(kUpRate3, 0) != 0) refuse("HiFT with more than 3 upsampling stages is not supported");
    for (int i = 0; i < 3; ++i) {
        if (p.upsample_rates[i] == 0) refuse(key(kUpRates[i]) + " must be > 0");
    }
}

//
// stage runners
//

// Whole requests: text in, LLM input out.
// TODO: the request's voice; the default (first) one until request params reach the stages
class CosyVoice3PreprocessingModelRunner : public ModelRunner {
public:
    explicit CosyVoice3PreprocessingModelRunner(const Shared & s) : s_(s), frontend_(s) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (s_.speakers.empty()) throw std::logic_error("cosyvoice-3-tts-streaming: preprocessing runs without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload tokens;
            tokens.tokens = frontend_.llm_input(inputs[i].text, s_.speakers[0]);
            out.push_back({batch.items[i].id, std::move(tokens), false});
        }
        return out;
    }

private:
    const Shared & s_;
    Frontend       frontend_;
};

// Prefill items: the LLM input into the KV cache of item.slot. Decode items: one speech token each.
class CosyVoice3TtsEngineModelRunner : public ModelRunner {
public:
    CosyVoice3TtsEngineModelRunner(const Shared & s, const SchedulerParams & params) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_  = std::make_unique<GraphRunner>(s.device);
        llm_ = std::make_unique<Llm>(s, *gr_, params.max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!llm_) throw std::logic_error("cosyvoice-3-tts-streaming: tts_engine runs without weights");
        for (const auto & item : batch.items) {
            if (slots_.is_new(item.slot, item.id)) {
                llm_->reset_slot(item.slot);
                llm_->seed(item.slot, uint64_t(item.id));
            }
        }

        const auto tokens = llm_->forward(batch, inputs);

        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            if (item.phase == Phase::Prefill) {
                out.push_back({item.id, {}, false});
            } else if (tokens[i] == Llm::kEnd) {
                StagePayload end; // the vocoder's last chunk runs without lookahead
                end.tokens = {Token2Wav::kEndOfSpeech};
                out.push_back({item.id, std::move(end), true});
            } else {
                StagePayload speech;
                speech.tokens = {tokens[i]};
                out.push_back({item.id, std::move(speech), false});
            }
        }
        return out;
    }

private:
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Llm>         llm_;
    SlotRequests                 slots_;
};

// Speech tokens in, PCM out; item.slot holds the request's tokens and mel (Token2Wav).
class CosyVoice3VocoderModelRunner : public ModelRunner {
public:
    explicit CosyVoice3VocoderModelRunner(const Shared & s) : s_(s) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_  = std::make_unique<GraphRunner>(s.device);
        t2w_ = std::make_unique<Token2Wav>(s, *gr_);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!t2w_) throw std::logic_error("cosyvoice-3-tts-streaming: vocoder runs without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) { // TODO: batch the items' flow and HiFT
            const auto & item = batch.items[i];
            if (slots_.is_new(item.slot, item.id)) t2w_->reset_slot(item.slot, s_.speakers[0]);
            StagePayload audio;
            audio.pcm = t2w_->push(item.slot, inputs[i].tokens);
            out.push_back({item.id, std::move(audio), false});
        }
        return out;
    }

private:
    const Shared &               s_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Token2Wav>   t2w_;
    SlotRequests                 slots_;
};

//
// schedulers
//

class CosyVoice3PreprocessingSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "cosyvoice3_preprocessing_simple_scheduler"; }
};

class CosyVoice3TtsEngineOmniScheduler : public OmniScheduler {
public:
    using OmniScheduler::OmniScheduler;
    const char * name() const override { return "cosyvoice3_tts_engine_omni_scheduler"; }
};

// The runner runs Token2Wav's flow, seconds long, one item after another: a second item in a
// batch would only hold back the first one's audio. So a batch is one request, picked each
// step: first those with no audio yet, oldest first, then the one whose audio runs out first
// if played from when its first tokens came. Token2Wav decides where a chunk ends (its hop
// grows and the first one depends on the voice's prompt); a request is woken once the tokens of
// its first hop are there, later once a chunk of tokens waits, and gives them all.
class CosyVoice3VocoderStreamingVocoderScheduler : public StreamingVocoderScheduler {
public:
    // first_audio: tokens before Token2Wav gives audio, at most; token_rate: tokens a second
    CosyVoice3VocoderStreamingVocoderScheduler(const SchedulerParams & params, int64_t first_audio, double token_rate)
        : StreamingVocoderScheduler(params), first_audio_(first_audio), token_rate_(token_rate),
          seen_(size_t(params.max_slots)) {}
    const char * name() const override { return "cosyvoice3_vocoder_streaming_vocoder_scheduler"; }

protected:
    bool is_ready(const Request & r) const override {
        // the first audio waits for no more tokens than its hop needs
        const int64_t need = r.n_past < first_audio_ ? first_audio_ - r.n_past : params().chunk;
        return r.n_pending >= need || (r.input_closed && r.n_pending > 0);
    }
    int64_t step_units(const Request & r) const override { return r.n_pending; }
    bool    fits(const ScheduleBatch &, const Request &, int64_t) const override { return false; }

    bool before(const Request & a, const Request & b) const override {
        const bool new_a = a.n_past < first_audio_, new_b = b.n_past < first_audio_;
        if (new_a != new_b) return new_a;
        if (new_a) return since(a) < since(b);
        return deadline(a) < deadline(b);
    }

    void plan(const std::vector<const Request *> & ready) override {
        for (const Request * r : ready) {
            Seen & s = seen_.at(size_t(r->slot));
            if (s.id != r->id) s = {r->id, r->ready_since};
        }
    }

private:
    struct Seen {
        RequestId         id = -1;
        Clock::time_point since;
    };

    // when its first tokens came: before plan() has seen it, now
    Clock::time_point since(const Request & r) const {
        const Seen & s = seen_.at(size_t(r.slot));
        return s.id == r.id ? s.since : r.ready_since;
    }
    // when a listener who started at since() runs out of the audio given so far
    Clock::time_point deadline(const Request & r) const {
        return since(r) + std::chrono::duration_cast<Clock::duration>(
                              std::chrono::duration<double>(double(r.n_past) / token_rate_));
    }

    int64_t           first_audio_;
    double            token_rate_;
    std::vector<Seen> seen_; // per slot
};

//
// model
//

class CosyVoice3 : public Model {
public:
    CosyVoice3(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        load(ml, device, s_, weights_);
    }

    const char * arch() const override { return "cosyvoice-3-tts-streaming"; }
    Task         task() const override { return Task::TTS; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }
    ModelCapabilities capabilities() const override { return {Capability::Speech}; }

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = "LLM " + std::to_string(p.n_layer) + " layers, d_model " + std::to_string(p.n_embd) +
                          ", " + std::to_string(p.speech_vocab_size) + " speech tokens at " +
                          std::to_string(p.token_rate) + " Hz, flow DiT " + std::to_string(p.dit_depth) + " layers, " +
                          std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        // TODO: tune from benchmarks
        SchedulerParams pre;                    // units: text bytes in, LLM input out

        SchedulerParams tts;                    // units: LLM input in, speech tokens out
        tts.max_slots     = 16;                 // each holds a KV cache of Llm::kMaxContext positions
        tts.prefill_chunk = 256;                // prompts are short; keeps decode latency flat

        SchedulerParams voc;                    // units: speech tokens in, PCM samples out; chunks are Token2Wav's
        voc.max_slots = tts.max_slots;
        voc.chunk     = s_.p.chunk_tokens;      // tokens that wake a request

        return {{
            {"preprocessing", SchedulerKind::Simple,           pre, "tts_engine"},
            {"tts_engine",    SchedulerKind::Omni,             tts, "vocoder"},
            {"vocoder",       SchedulerKind::StreamingVocoder, voc, ""},
        }};
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<CosyVoice3PreprocessingSimpleScheduler>(stage.params);
        if (stage.name == "tts_engine")    return std::make_unique<CosyVoice3TtsEngineOmniScheduler>(stage.params);
        if (stage.name == "vocoder") {
            // the first hop, padded so that the prompt and it make whole chunks, and the lookahead
            const int64_t chunk = s_.p.chunk_tokens;
            int64_t first_audio = chunk + int64_t(s_.p.pre_lookahead_len); // no voice loaded: no padding
            for (const Speaker & sp : s_.speakers) {
                const int64_t pad = (chunk - int64_t(sp.speech_tokens.size()) % chunk) % chunk;
                first_audio = std::max(first_audio, chunk + pad + int64_t(s_.p.pre_lookahead_len));
            }
            return std::make_unique<CosyVoice3VocoderStreamingVocoderScheduler>(stage.params, first_audio, double(s_.p.token_rate));
        }
        throw std::invalid_argument("cosyvoice-3-tts-streaming has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<CosyVoice3PreprocessingModelRunner>(s_);
        if (stage.name == "tts_engine")    return std::make_unique<CosyVoice3TtsEngineModelRunner>(s_, stage.params);
        if (stage.name == "vocoder")       return std::make_unique<CosyVoice3VocoderModelRunner>(s_);
        throw std::invalid_argument("cosyvoice-3-tts-streaming has no stage " + stage.name);
    }

private:
    Shared                   s_;        // the runners hold references: the model outlives them
    std::unique_ptr<Weights> weights_;  // null when loaded without weights
    size_t                   n_tensors_;
};

void load_frontend(ModelLoader & ml, Shared & s) {
    const Params & p = s.p;
    Vocab & v = s.vocab;
    v.tokens = ml.get_str_array(kTokens);
    if (v.tokens.size() > p.n_text_vocab) {
        throw std::runtime_error("cosyvoice-3-tts-streaming: " + ml.path() + ": " + std::to_string(v.tokens.size()) +
                                 " tokenizer tokens, the LLM has " + std::to_string(p.n_text_vocab) + " text embeddings");
    }
    for (size_t i = 0; i < v.tokens.size(); ++i) v.ids.emplace(v.tokens[i], int32_t(i));
    const std::vector<std::string> merges = ml.get_str_array(kMerges);
    for (size_t i = 0; i < merges.size(); ++i) v.merges.emplace(merges[i], int32_t(i));
    for (const std::string & sp : ml.get_str_array(kSpecials)) {
        const auto it = v.ids.find(sp);
        if (it == v.ids.end()) throw std::runtime_error("cosyvoice-3-tts-streaming: special token '" + sp + "' has no id");
        v.specials.push_back({sp, it->second});
    }
    std::stable_sort(v.specials.begin(), v.specials.end(),
                     [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

    // token ids are stored as floats (exact below 2^24): read_host gives floats
    auto ids = [&](const std::string & name, uint32_t bound) {
        std::vector<int32_t> out;
        for (float f : ml.read_host(name, {-1})) {
            if (f < 0 || f >= float(bound) || f != float(int32_t(f))) {
                throw std::runtime_error("cosyvoice-3-tts-streaming: " + ml.path() + ": tensor '" + name + "' holds " +
                                         std::to_string(f) + ", expected an id below " + std::to_string(bound));
            }
            out.push_back(int32_t(f));
        }
        return out;
    };
    for (const std::string & name : ml.get_str_array(kSpeakers)) {
        Speaker sp;
        sp.name          = name;
        sp.prompt_text   = ids("spk." + name + ".prompt_text", p.n_text_vocab);
        sp.speech_tokens = ids("spk." + name + ".speech_tokens", p.speech_vocab_size);
        sp.mel           = ml.read_host("spk." + name + ".mel", {p.n_mel, int64_t(sp.speech_tokens.size()) * p.token_mel_ratio});
        sp.embedding     = ml.read_host("spk." + name + ".embedding", {p.spk_embed_dim});
        s.speakers.push_back(std::move(sp));
    }
}

} // namespace

void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.p = load_params(ml);
    check_supported(ml, s.p);
    if (!device) return;
    s.llm    = LlmWeights::declare(ml, s.p);
    s.flow   = FlowWeights::declare(ml, s.p);
    s.hift   = HiftWeights::declare(ml, s.p);
    load_frontend(ml, s);
    weights  = ml.load(device);
    s.device = device;
}

} // namespace cosyvoice_3_tts_streaming

std::unique_ptr<Model> load_cosyvoice_3_tts_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    if (!cosyvoice_3_tts_streaming::matches(ml)) {
        return nullptr;
    }
    return std::make_unique<cosyvoice_3_tts_streaming::CosyVoice3>(ml, device);
}

} // namespace vwedjat
