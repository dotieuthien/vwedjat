// Cohere Transcribe 2.0: speech recognition of whole utterances in 14 languages, a conformer
// encoder and an autoregressive Transformer decoder.
//
// Pipeline:  encoder [simple] -> decoder [omni]
//            encoder: PCM -> log-mel -> conformer -> projector, whole utterances. A request gets
//                     its decoder slot here, its frames stay on the device, and the stage returns
//                     before they are there.
//            decoder: a request brings the lease of its slot (Prefill), then its cross-attention K/V,
//                     its prompt and a token a step with every other request being transcribed (Decode)
//            The two stages run on their own threads and share the decoder's slots (Link).
//
// Checkpoint: CohereLabs/cohere-transcribe-2.0 as published, safetensors in bfloat16 with
// config.json, processor_config.json, generation_config.json and tokenizer.json.
// Or the two GGUF files of llama.cpp's converter (ggml-org/cohere-transcribe-2.0-GGUF), next to
// each other: --model takes the decoder's, the encoder's is mmproj-<the same name>.
//
// Transcription is greedy, verbatim and punctuated. Not implemented: the "clean" transcript
// mode and the word timestamp heads (aux_ctc.*).

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"

#include <gguf.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <filesystem>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

namespace vwedjat {
namespace cohere_transcribe_2 {
namespace {

//
// hparams and tokenizer: safetensors, and the two GGUF files of llama.cpp's converter
//

const char * const kConfigs[] = {"encoder_config.", "decoder_config."};
const std::string  kFeatures  = "processor_config.json:feature_extractor.";

uint32_t    u32(const ModelLoader & ml, const std::string & key) { return ml.get_u32({nullptr, key.c_str()}); }
float       f32(const ModelLoader & ml, const std::string & key) { return ml.get_f32({nullptr, key.c_str()}); }
std::string str(const ModelLoader & ml, const std::string & key) { return ml.get_str({nullptr, key.c_str()}); }

// The GGUF files of llama.cpp's converter: the decoder and the tokenizer in one, the encoder
// in another next to it, "mmproj-<name of the first>" or the only mmproj-*.gguf there.
constexpr const char * kGgufArch = "cohere_asr_v2";

std::string mmproj_of(const std::string & decoder) {
    namespace fs = std::filesystem;
    const fs::path file(decoder), dir = file.has_parent_path() ? file.parent_path() : fs::path(".");
    const fs::path same = dir / ("mmproj-" + file.filename().string());
    if (fs::exists(same)) return same.string();
    std::vector<std::string> found;
    for (const fs::directory_entry & e : fs::directory_iterator(dir)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("mmproj", 0) == 0 && e.path().extension() == ".gguf") found.push_back(e.path().string());
    }
    if (found.size() == 1) return found.front();
    throw std::runtime_error("cohere-transcribe-2: " + decoder + " is the decoder; its encoder, " + same.filename().string() +
                             ", is not next to it" + (found.empty() ? "" : ", and there are " + std::to_string(found.size()) + " other mmproj files"));
}

void rename_gguf(ModelLoader & dec, ModelLoader & enc) {
    dec.rename(Format::GGUF, {
        {R"(^token_embd\.)", "transf_decoder._decoder.embedding.token_embedding."},
        {R"(^output_norm\.)", "transf_decoder._decoder.final_norm."},
        {R"(^blk\.(\d+)\.attn_norm\.)", "transf_decoder._decoder.layers.$1.self_norm."},
        {R"(^blk\.(\d+)\.attn_output\.)", "transf_decoder._decoder.layers.$1.self_attention.o_proj."},
        {R"(^blk\.(\d+)\.attn_([qk])_norm\.)", "transf_decoder._decoder.layers.$1.self_attention.$2_norm."},
        {R"(^blk\.(\d+)\.attn_([qkv])\.)", "transf_decoder._decoder.layers.$1.self_attention.$2_proj."},
        {R"(^blk\.(\d+)\.ffn_norm\.)", "transf_decoder._decoder.layers.$1.ffn_norm."},
        {R"(^blk\.(\d+)\.ffn_(up|gate|down)\.)", "transf_decoder._decoder.layers.$1.ffn.$2_proj."},
        {R"(^dec\.blk\.(\d+)\.cross_attn_norm\.)", "transf_decoder._decoder.layers.$1.cross_norm."},
        {R"(^dec\.blk\.(\d+)\.cross_attn_([qk])_norm\.)", "transf_decoder._decoder.layers.$1.cross_attention.$2_norm."},
        {R"(^dec\.blk\.(\d+)\.cross_attn_([qkvo])\.)", "transf_decoder._decoder.layers.$1.cross_attention.$2_proj."},
    });
    enc.rename(Format::GGUF, {
        {R"(^a\.conv1d\.)", "encoder.pre_encode.conv."},
        {R"(^a\.pre_encode\.out\.)", "encoder.pre_encode.out."},
        {R"(^a\.post_ln\.)", "encoder.final_norm."},
        {R"(^mm\.a\.fc\.)", "transf_decoder._decoder.encoder_bridge."},
        {R"(^a\.blk\.(\d+)\.ffn_(up|gate|down)\.)", "encoder.layers.$1.feed_forward1.$2_proj."},
        {R"(^a\.blk\.(\d+)\.ffn_(up|gate|down)_1\.)", "encoder.layers.$1.feed_forward2.$2_proj."},
        {R"(^a\.blk\.(\d+)\.ffn_norm\.)", "encoder.layers.$1.norm_feed_forward1."},
        {R"(^a\.blk\.(\d+)\.ffn_norm_1\.)", "encoder.layers.$1.norm_feed_forward2."},
        {R"(^a\.blk\.(\d+)\.ln1\.)", "encoder.layers.$1.norm_self_att."},
        {R"(^a\.blk\.(\d+)\.attn_([qk])_norm\.)", "encoder.layers.$1.self_attn.$2_norm."},
        {R"(^a\.blk\.(\d+)\.attn_([qkv]|out)\.)", "encoder.layers.$1.self_attn.linear_$2."},
        {R"(^a\.blk\.(\d+)\.norm_conv\.)", "encoder.layers.$1.norm_conv."},
        {R"(^a\.blk\.(\d+)\.conv_pw([12])\.)", "encoder.layers.$1.conv.pointwise_conv$2."},
        {R"(^a\.blk\.(\d+)\.conv_dw\.)", "encoder.layers.$1.conv.depthwise_conv."},
        {R"(^a\.blk\.(\d+)\.conv_norm\.)", "encoder.layers.$1.conv.batch_norm."},
    });
}

// What the files do not say is what the converter checks before it writes them (the kind of
// features, RoPE and activations), and the length the model's generation_config.json sets.
Params load_params_gguf(const ModelLoader & dec, const ModelLoader & enc) {
    const auto num = [](const ModelLoader & ml, const std::string & key) { return ml.get_u32({key.c_str(), nullptr}); };
    const std::string d = std::string(kGgufArch) + ".", a = "clip.audio.";
    const auto refuse = [&](const std::string & why) { throw std::runtime_error("cohere-transcribe-2: " + enc.path() + ": " + why); };
    if (const std::string type = enc.get_str({"clip.projector_type", nullptr}, ""); type != kGgufArch) {
        refuse("projector '" + type + "', expected " + kGgufArch);
    }
    if (num(enc, a + "subsampling_factor") != 8) refuse("a subsampling factor other than 8");
    Params p;
    p.sample_rate = 16000;
    p.n_mels      = num(enc, a + "num_mel_bins");
    p.n_fft       = 512;
    p.win_length  = 400;
    p.hop_length  = 160;
    p.preemph     = 0.97f;
    p.dither      = 1e-5f;
    p.max_clip_s  = 35;
    p.enc_embd    = num(enc, a + "embedding_length");
    p.enc_layers  = num(enc, a + "block_count");
    p.enc_heads   = num(enc, a + "attention.head_count");
    p.enc_ff      = num(enc, a + "feed_forward_length");
    p.conv_kernel = num(enc, a + "conv_kernel_size");
    p.enc_eps     = enc.get_f32({(a + "attention.layer_norm_epsilon").c_str(), nullptr});
    p.enc_rope_base = 10000.0f;
    const TensorInfo * conv = enc.find_tensor("a.conv1d.0.weight");
    if (!conv || conv->shape.size() != 4) refuse("no a.conv1d.0.weight of four dimensions");
    p.sub_channels = uint32_t(conv->shape[3]);
    p.vocab_size    = uint32_t(dec.get_str_array({"tokenizer.ggml.tokens", nullptr}).size());
    p.dec_embd      = num(dec, d + "embedding_length");
    p.dec_layers    = num(dec, d + "block_count");
    p.dec_heads     = num(dec, d + "attention.head_count");
    p.dec_kv_heads  = num(dec, d + "attention.head_count_kv");
    p.dec_head_dim  = num(dec, d + "attention.key_length");
    p.dec_ff        = num(dec, d + "feed_forward_length");
    p.dec_eps       = dec.get_f32({(d + "attention.layer_norm_rms_epsilon").c_str(), nullptr});
    p.dec_rope_base = dec.get_f32({(d + "rope.freq_base").c_str(), nullptr});
    p.eos_id        = num(dec, "tokenizer.ggml.eos_token_id");
    p.start_id      = num(dec, d + "decoder_start_token_id");
    p.max_length    = 512;
    if (p.n_mels == 0 || p.n_mels % 8 != 0 || p.conv_kernel % 2 != 1 || p.enc_heads == 0 || p.enc_embd % p.enc_heads != 0 ||
        p.dec_kv_heads == 0 || p.dec_heads % p.dec_kv_heads != 0) {
        refuse("mel bins, a convolution kernel or attention heads that the model cannot have");
    }
    return p;
}

void load_tokenizer_gguf(const ModelLoader & ml, Shared & s) {
    s.vocab = ml.get_str_array({"tokenizer.ggml.tokens", nullptr});
    s.special.assign(s.vocab.size(), false);
    gguf_context * g = gguf_init_from_file(ml.path().c_str(), {/*no_alloc =*/ true, /*ctx =*/ nullptr}); // the loader has no arrays of integers
    const int64_t id = g ? gguf_find_key(g, "tokenizer.ggml.token_type") : -1;
    const bool ok = id >= 0 && gguf_get_arr_type(g, id) == GGUF_TYPE_INT32 && gguf_get_arr_n(g, id) == s.vocab.size();
    for (size_t i = 0; ok && i < s.vocab.size(); ++i) {
        if (static_cast<const int32_t *>(gguf_get_arr_data(g, id))[i] != 3) continue; // LLAMA_TOKEN_TYPE_CONTROL
        s.special[i] = true;
        s.token_ids[s.vocab[i]] = int32_t(i);
    }
    if (g) gguf_free(g);
    if (!ok || s.p.eos_id >= s.vocab.size() || s.p.start_id >= s.vocab.size()) {
        throw std::runtime_error("cohere-transcribe-2: " + ml.path() + ": tokenizer.ggml.token_type or the special tokens do not fit the vocabulary");
    }
    s.languages = ml.get_str_array({"general.languages", nullptr});
    for (const std::string & l : s.languages) prompt(s, l); // every token a prompt needs is there
}

bool matches(const ModelLoader & ml) {
    if (ml.format() == Format::GGUF) return ml.get_str({"general.architecture", nullptr}, "") == kGgufArch;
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

// Whether the device has flash attention for heads of this size: CUDA's has kernels for some
bool has_flash(ggml_backend_dev_t device, int64_t head_dim, int64_t n_heads) {
    const GgmlContext ctx(ggml_init({16 * ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true}));
    if (!ctx) return false;
    const auto heads = [&] { return ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, head_dim, 32, n_heads, 1); };
    ggml_tensor * mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, 32, 32, 1, 1);
    return ggml_backend_dev_supports_op(device, ggml_flash_attn_ext(ctx.get(), heads(), heads(), heads(), mask, 1.0f, 0.0f, 0.0f));
}

void set_device(Shared & s, ggml_backend_dev_t device) {
    s.device        = device;
    s.flash_encoder = ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU && has_flash(device, s.p.enc_embd / s.p.enc_heads, s.p.enc_heads);
}

void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    s.enc = EncoderWeights::declare(ml, s.p);
    s.dec = DecoderWeights::declare(ml, s.p);
    ml.ignore_prefix("aux_ctc.");      // word timestamps
    ml.ignore_prefix("preprocessor."); // the filterbank and window in bf16: computed here, as the feature extractor does
    // fp8_scales.safetensors, next to the weights: activation scales for FP8 inference, by layer ("0.conv...")
    for (uint32_t l = 0; l < s.p.enc_layers; ++l) ml.ignore_prefix(std::to_string(l) + ".");
    s.qkv         = std::make_unique<QkvWeights>(ml, s.p, device);
    weights       = ml.load(device);
    set_device(s, device);
}

//
// stage runners
//

// What the two stages of one pipeline share. The decoder's runner makes it.
class Link {
public:
    Link(const Shared & s, int max_slots)
        : kv(std::make_unique<CohereDecoderKVCachePool>(s.p, s.device, max_slots)),
          frames(s.p, s.device, max_slots), encoder(std::make_unique<Encoder>(s)),
          slots(std::make_unique<SlotLedger>(max_slots)) {}

    std::unique_ptr<CohereDecoderKVCachePool> kv;
    EncodedFrames                             frames;
    std::unique_ptr<Encoder>                  encoder; // after the frames its graphs write
    std::unique_ptr<SlotLedger>               slots;

    // The encoder has more to do than one part takes: a decoder step would delay all of it.
    bool backlog() { return preparing_ || !encoder->done(last_part_); }
    class Backlog { // while a group is submitted
    public:
        Backlog(Link & link, bool on) : link_(link), on_(on) {
            if (on_) link_.preparing_ = true;
        }
        ~Backlog() {
            if (on_) link_.preparing_ = false;
        }
        void submitted(int64_t part) {
            if (on_) link_.last_part_ = part;
        }

    private:
        Link &     link_;
        const bool on_;
    };

private:
    std::atomic<bool>    preparing_{false};
    std::atomic<int64_t> last_part_{0};
};

// Where the encoder's runner and scheduler find the link: they are made before the decoder's runner
using LinkHolder = std::shared_ptr<std::shared_ptr<Link>>;

// Stage "encoder". Each item is the whole PCM of one request (the stage's input is closed).
// Output: tokens {lease of its decoder slot, encoder frames, language or -1}, nothing for audio
// too short for a frame. The slot has its frames once the lease's part is done. A request that got a ticket
// brings the frames themselves too, as features.
class CohereAsrEncoderModelRunner : public ModelRunner {
public:
    CohereAsrEncoderModelRunner(const Shared & s, LinkHolder link) : s_(s), holder_(std::move(link)) {}

    void admit(int slot, const std::map<std::string, std::string> & params) override {
        if (size_t(slot) >= languages_.size()) languages_.resize(size_t(slot) + 1, -1);
        const auto it = params.find("language");
        languages_[size_t(slot)] = it == params.end() ? -1 : find_language(s_, it->second);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!s_.device) throw std::runtime_error("cohere-transcribe-2: the model was loaded without weights");
        if (!*holder_) throw std::logic_error("cohere-transcribe-2: the encoder of a pipeline without a decoder");
        Link & link = **holder_;
        std::vector<ModelRunnerOutput> out;
        std::vector<size_t>            order; // of the requests to encode
        int64_t                        longest = 0;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const int64_t n = int64_t(inputs[i].pcm.size());
            // The server splits long uploads (pipeline_config().audio_chunking); a client of the
            // library must do so too. Such a request is alone in its batch (the scheduler's fits()).
            if (n > s_.p.max_samples()) {
                throw std::runtime_error("cohere-transcribe-2: " + std::to_string(n / s_.p.sample_rate) + " s of audio, the model takes at most " +
                                         std::to_string(s_.p.max_clip_s) + " s at once");
            }
            out.push_back({batch.items[i].id, {}, true});
            if (s_.p.mel_frames(n) >= 2) order.push_back(i);
            longest = std::max(longest, n);
        }
        if (order.empty()) return out;

        if (link.slots->available() == 0) { // the scheduler sends one then
            send_with_ticket(link, inputs[order.at(0)].pcm, language(batch.items[order[0]].slot), out[order[0]].data);
            return out;
        }
        const std::vector<SlotLedger::Lease> leases = link.slots->reserve(int(order.size())); // in arrival order
        for (size_t k = 0; k < order.size(); ++k) {
            out[order[k]].data.tokens = {leases[k].id, int32_t(Params::encoder_frames(s_.p.mel_frames(int64_t(inputs[order[k]].pcm.size())))),
                                         language(batch.items[order[k]].slot)};
        }
        const auto fits = [&](size_t n, int64_t samples) {
            return n <= Encoder::kPartClips && int64_t(n) * samples <= Encoder::kPartSeconds * int64_t(s_.p.sample_rate);
        };
        Link::Backlog backlog(link, !fits(order.size(), longest));
        try {
            // parts of clips close in length, the shortest first
            std::vector<size_t> by_length(order.size());
            std::iota(by_length.begin(), by_length.end(), size_t(0));
            const auto samples = [&](size_t k) { return int64_t(inputs[order[k]].pcm.size()); };
            std::stable_sort(by_length.begin(), by_length.end(), [&](size_t a, size_t b) { return samples(a) < samples(b); });
            int64_t part = 0;
            for (size_t at = 0; at < by_length.size();) {
                size_t n = 1;
                while (at + n < by_length.size() && fits(n + 1, samples(by_length[at + n]))) ++n;
                std::vector<const std::vector<float> *> pcm;
                std::vector<int>                        slots;
                for (size_t k = at; k < at + n; ++k) {
                    pcm.push_back(&inputs[order[by_length[k]]].pcm);
                    slots.push_back(leases[by_length[k]].slot);
                }
                part = link.encoder->submit(pcm, slots, link.frames);
                for (size_t k = at; k < at + n; ++k) link.slots->submitted(leases[by_length[k]].id, part);
                backlog.submitted(part);
                at += n;
            }
            // the decoder could not tell when the backlog ends
            if (!link.encoder->can_poll()) link.encoder->wait(part);
        } catch (...) {
            link.slots->drop(leases);
            throw;
        }
        return out;
    }

private:
    int32_t language(int slot) const { return size_t(slot) < languages_.size() ? languages_[size_t(slot)] : -1; }

    void send_with_ticket(Link & link, const std::vector<float> & pcm, int32_t language, StagePayload & out) {
        const int64_t n_frames = Params::encoder_frames(s_.p.mel_frames(int64_t(pcm.size())));
        link.encoder->wait(link.encoder->submit({&pcm}, {link.frames.spare()}, link.frames));
        out.features = link.frames.get(link.frames.spare(), n_frames);
        out.tokens   = {link.slots->ticket().id, int32_t(n_frames), language};
    }

    const Shared &       s_;
    const LinkHolder     holder_;
    std::vector<int32_t> languages_; // by slot of the stage: index in s_.languages, -1 to detect it
};

// Stage "decoder". A Prefill item is the lease of a request's slot, a Decode item its prompt
// or one more token of its transcript. A batch mixes them: two graphs, one of each length.
//
// A request ends in Decode only. Its lease can come before the message that closes its
// input, and the stage would take that message, after the request ended, for a new request.
class CohereAsrDecoderModelRunner : public ModelRunner {
public:
    CohereAsrDecoderModelRunner(const Shared & s, const SchedulerParams & params, std::shared_ptr<Link> link) // null: without weights
        : s_(s), link_(std::move(link)), max_batch_size_(size_t(params.max_batch_size)), requests_(size_t(params.max_slots)) {
        if (!link_) return; // run_batch fails
        gr_      = std::make_unique<GraphRunner>(s.device, stage_threads(s.device));
        decoder_ = std::make_unique<Decoder>(s, *gr_, *link_->kv);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!decoder_) throw std::runtime_error("cohere-transcribe-2: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        std::vector<bool>              here(requests_.size(), false);
        std::vector<size_t>            joining, going; // items
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            Request &         rq   = requests_.at(size_t(item.slot));
            here[size_t(item.slot)] = true;
            if (holds_.is_new(item.slot, item.id)) leave(rq); // the one before was cancelled
            out.push_back({item.id, {}, false});
            if (item.phase == Phase::Prefill) {
                join(rq, inputs[i]);
                continue;
            }
            rq.decodes = true;
            if (!rq.lease.id) { // the audio was too short for a frame
                out[i].finished = true;
                continue;
            }
            if (rq.lease.slot < 0) {
                if (!link_->slots->seat(rq.lease)) continue; // the next step tries again
                link_->frames.set(rq.lease.slot, rq.frames);
                rq.frames = {};
            }
            (rq.last < 0 ? joining : going).push_back(i);
        }
        // a batch with room has every request that decodes: one that is missing was cancelled
        for (size_t k = 0; k < requests_.size() && batch.items.size() < max_batch_size_; ++k) {
            if (!here[k] && requests_[k].decodes) leave(requests_[k]);
        }
        if (joining.empty() && going.empty()) return out;

        const auto now = Clock::now();
        if (link_->backlog() && now - last_step_ < kMaxYield) {
            std::this_thread::sleep_for(kPoll);
            return out;
        }
        last_step_ = now;
        const auto request = [&](size_t i) -> Request & { return requests_[size_t(batch.items[i].slot)]; };
        const auto run = [&](const std::vector<size_t> & items, const std::function<std::vector<int32_t>(const Request &)> & tokens_of) {
            std::vector<int>                  slots;
            std::vector<std::vector<int32_t>> tokens;
            for (const size_t i : items) {
                slots.push_back(request(i).lease.slot);
                tokens.push_back(tokens_of(request(i)));
            }
            const std::vector<int32_t> next = decoder_->forward(slots, tokens);
            for (size_t k = 0; k < items.size(); ++k) take(request(items[k]), next[k], out[items[k]]);
        };
        if (!going.empty()) run(going, [](const Request & rq) { return std::vector<int32_t>{rq.last}; });
        if (!joining.empty()) {
            std::vector<Decoder::Source> sources;
            for (const size_t i : joining) {
                link_->encoder->wait(request(i).lease.part);
                sources.push_back({request(i).lease.slot, request(i).n_frames});
            }
            // a few at a time, for the memory of a graph, and close in length, for the padding
            std::sort(sources.begin(), sources.end(), [](const Decoder::Source & a, const Decoder::Source & b) { return a.n_frames < b.n_frames; });
            for (size_t at = 0; at < sources.size(); at += Encoder::kPartClips) {
                const auto first = sources.begin() + int64_t(at), last = sources.begin() + int64_t(std::min(sources.size(), at + Encoder::kPartClips));
                decoder_->begin({first, last}, link_->frames);
            }
            run(joining, [&](const Request & rq) { return prompt(s_, rq.language < 0 ? "" : s_.languages.at(size_t(rq.language))); });
        }
        return out;
    }

private:
    struct Request {
        SlotLedger::Lease lease;
        std::vector<float> frames;         // those a ticket came with, until it has a slot
        int64_t           n_frames = 0;    // of the encoder
        int32_t           language = -1;   // index in s_.languages, -1: the model detects it
        bool              decodes = false; // its input is closed
        int32_t           last    = -1;    // the token that follows what the decoder has read; none before the prompt
        Detokenizer       text;
        std::string       transcript;      // so far
    };

    void join(Request & rq, const StagePayload & in) {
        if (rq.lease.id || in.tokens.size() != 3) {
            throw std::logic_error("cohere-transcribe-2: a request came to the decoder with " + std::to_string(in.tokens.size()) +
                                   " numbers, expected its lease, frames and language, once");
        }
        rq.lease = link_->slots->claim(in.tokens[0]);
        rq.n_frames = in.tokens[1];
        rq.language = in.tokens[2];
        rq.frames   = in.features;
    }
    // Greedy: the most likely token is the next one of the transcript. The transcript leaves the
    // stage once, whole: a message per token and request costs the server more than the token.
    void take(Request & rq, int32_t token, ModelRunnerOutput & to) {
        const bool ended = token == int32_t(s_.p.eos_id);
        rq.last = token;
        if (!ended) rq.transcript += rq.text.add(s_, token);
        if (ended || decoder_->n_past(rq.lease.slot) + 1 >= int(s_.p.max_length)) { // with this token, not read yet
            to.data.text = rq.transcript + rq.text.finish();
            to.finished = true;
            leave(rq);
        }
    }
    void leave(Request & rq) {
        if (rq.lease.slot >= 0) decoder_->end(rq.lease.slot);
        if (rq.lease.id) link_->slots->release(rq.lease);
        rq = Request{};
    }

    // Under a backlog of the encoder the decoder steps only so often
    static constexpr std::chrono::milliseconds kMaxYield{100};
    static constexpr std::chrono::microseconds kPoll{500}; // ggml has no wait for an event with a limit

    const Shared &               s_;
    std::shared_ptr<Link>        link_;
    const size_t                 max_batch_size_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Decoder>     decoder_;
    SlotRequests                 holds_;
    std::vector<Request>         requests_; // by slot of the stage
    Clock::time_point            last_step_{};
};

//
// schedulers
//

// encoder: requests in arrival order, as many as there are free decoder slots, while the
// batch padded to its longest stays within max_batch_units samples; none while no slot is
// free, but for one with a ticket now and then. One longer than the model takes runs alone: it fails without the others.
class CohereAsrEncoderSimpleScheduler : public SimpleScheduler {
public:
    CohereAsrEncoderSimpleScheduler(const SchedulerParams & params, int64_t max_samples, LinkHolder link)
        : SimpleScheduler(params), max_samples_(max_samples), holder_(std::move(link)) {}
    const char * name() const override { return "cohere_asr_encoder_simple_scheduler"; }

protected:
    Clock::duration hold(const std::vector<const Request *> & /*ready*/, Clock::time_point now) const override {
        free_ = *holder_ ? (*holder_)->slots->available() : INT_MAX;
        if (free_ > 0) {
            full_ = false;
            return Clock::duration::zero();
        }
        if (!full_) full_since_ = now;
        full_ = true;
        if (now - full_since_ < kTicket) return kPoll;
        full_ = false; // one with a ticket, then wait again
        return Clock::duration::zero();
    }
    bool fits(const ScheduleBatch & batch, const Request & /*r*/, int64_t n) const override {
        int64_t longest = n;
        for (const BatchItem & item : batch.items) longest = std::max(longest, item.n_units);
        const int64_t count = int64_t(batch.items.size()) + 1;
        return count <= free_ && longest <= max_samples_ && longest * count <= params().max_batch_units;
    }

private:
    static constexpr Clock::duration kPoll = std::chrono::milliseconds(1);
    // Without a free slot for this long, one request goes with a ticket (SlotLedger). Harmless
    // when the slots are only busy, and rare: a decoder under load gives slots back all the time.
    static constexpr Clock::duration kTicket = std::chrono::seconds(1);

    const int64_t    max_samples_;
    const LinkHolder holder_;
    mutable int               free_ = 0;     // slots, at hold()
    mutable bool              full_ = false; // no slot was free at the last hold()
    mutable Clock::time_point full_since_{};
};

// decoder: OmniScheduler gives every request being transcribed its next token, then lets
// waiting ones join while the batch has room. A Prefill is a lease, which
// must come at once: prefill_chunk does not apply, and max_batch_units must never cut one.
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
    ModelCapabilities capabilities() const override { return {Capability::Transcription}; }

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = "encoder " + std::to_string(p.enc_layers) + " layers of " + std::to_string(p.enc_embd) + ", decoder " +
                          std::to_string(p.dec_layers) + " layers of " + std::to_string(p.dec_embd) + ", vocab " +
                          std::to_string(p.vocab_size) + ", " + std::to_string(s_.languages.size()) + " languages, up to " +
                          std::to_string(p.max_clip_s) + " s of audio and " + std::to_string(p.max_length) + " tokens, " +
                          std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count() + s_.p.enc_layers + (s_.audio ? s_.audio->count() : 0)) + " tensors, " + std::to_string((weights_->bytes() + s_.qkv->bytes() + (s_.audio ? s_.audio->bytes() : 0)) >> 20) +
                   " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        SchedulerParams dec; // units: numbers of a lease in Prefill, tokens in Decode
        dec.max_slots       = 256; // a slot holds 24 MiB of K/V
        dec.max_batch_size  = dec.max_slots;
        dec.max_batch_units = kNoUnitLimit;
        SchedulerParams enc; // units: PCM samples
        enc.max_slots       = 1024; // requests that wait for a decoder slot: their samples only
        enc.max_batch_size  = 256;
        enc.max_batch_units = int64_t(2560) * s_.p.sample_rate; // padded audio per batch
        PipelineConfig config{{
            {"encoder", SchedulerKind::Simple, enc, "decoder"},
            {"decoder", SchedulerKind::Omni, dec, ""},
        }};
        config.audio_chunking.enabled          = true;
        config.audio_chunking.max_audio_clip_s = double(s_.p.max_clip_s);
        return config;
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "encoder") return std::make_unique<CohereAsrEncoderSimpleScheduler>(stage.params, s_.p.max_samples(), new_holder(&Encoders::scheduler));
        if (stage.name == "decoder") return std::make_unique<CohereAsrDecoderOmniScheduler>(stage.params);
        throw std::invalid_argument("cohere-transcribe-2 has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "encoder") return std::make_unique<CohereAsrEncoderModelRunner>(s_, new_holder(&Encoders::runner));
        if (stage.name == "decoder") return std::make_unique<CohereAsrDecoderModelRunner>(s_, stage.params, link(stage.params.max_slots));
        throw std::invalid_argument("cohere-transcribe-2 has no stage " + stage.name);
    }

private:
    // A pipeline makes its stages one after the other on one thread, the decoder last: its link
    // goes to the last encoder runner and scheduler that this thread made. Others, made to look
    // at them, stay without.
    struct Encoders {
        LinkHolder runner, scheduler;
    };
    LinkHolder new_holder(LinkHolder Encoders::* of) const {
        std::lock_guard<std::mutex> lock(encoders_mu_);
        return encoders_[std::this_thread::get_id()].*of = std::make_shared<std::shared_ptr<Link>>();
    }
    std::shared_ptr<Link> link(int max_slots) const {
        if (!s_.device) return nullptr;
        auto link = std::make_shared<Link>(s_, max_slots);
        std::lock_guard<std::mutex> lock(encoders_mu_);
        const Encoders e = encoders_[std::this_thread::get_id()];
        encoders_.erase(std::this_thread::get_id());
        for (const LinkHolder & h : {e.runner, e.scheduler}) {
            if (h) *h = link;
        }
        return link;
    }

    std::unique_ptr<Weights>                    weights_;
    Shared                                      s_;
    size_t                                      n_tensors_;
    mutable std::mutex                          encoders_mu_;
    mutable std::map<std::thread::id, Encoders> encoders_;
};

} // namespace

void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    if (ml.format() == Format::GGUF) {
        const std::unique_ptr<ModelLoader> audio = ModelLoader::open(mmproj_of(ml.path()));
        s.p = load_params_gguf(ml, *audio);
        load_tokenizer_gguf(ml, s);
        if (!device) return;
        rename_gguf(ml, *audio);
        s.enc = EncoderWeights::declare(*audio, s.p);
        s.dec = DecoderWeights::declare(ml, s.p);
        for (const char * t : {"a.mel_filters", "a.window"}) audio->ignore_prefix(t); // computed here, as the converter does
        s.qkv   = std::make_unique<QkvWeights>(*audio, s.p, device);
        s.audio = audio->load(device);
        weights = ml.load(device);
        set_device(s, device);
        return;
    }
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
