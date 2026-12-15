// VieNeu-TTS v3 Turbo (pnnbao-ump/VieNeu-TTS-v3-Turbo on Hugging Face): Vietnamese and
// English text to 48 kHz speech, streamed.
//
// Pipeline (sglang-omni's MOSS-TTS Local, the same kind of model):
//   preprocessing [simple]             text -> chunks -> sea-g2p phonemes -> prompt tokens
//   tts_engine    [omni]               prompt -> semantic backbone (Qwen3 decoder) -> per frame
//                                      of 80 ms, acoustic decoder -> EOS + 16 codes
//   vocoder       [streaming_vocoder]  codes -> MOSS audio tokenizer decoder -> PCM, two frames
//                                      first, then four at a time
//
// Checkpoints:
//   GGUF         one file with the model, the codec and the tokenizer, under the keys and
//                tensor names below, which a converter must write; the codec's weight norm
//                folded, its encoder left out.
//                TODO: tools/convert/vieneu_to_gguf.py
//   safetensors  a folder holding the files of the two original repos:
//                  config.json, model.safetensors   pnnbao-ump/VieNeu-TTS-v3-Turbo, update/
//                  tokenizer.json                   pnnbao-ump/VieNeu-TTS-v3-Turbo
//                  model-00001-of-00001.safetensors OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano
//                  speech_tokenizer/config.json     OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano
//                Their tensors are renamed to the GGUF names (rename_safetensors()).

#include "models/vieneu_3_turbo_tts_streaming/vieneu_3_turbo_tts_streaming.hpp"

#include <vwedjat/model.hpp>

#include <nlohmann/json.hpp>

#include <ggml-backend.h>

#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace vwedjat {
namespace vieneu_3_turbo_tts_streaming {
namespace {

// hparams: the GGUF key, and the path in the original config files
const Key kArch          {"general.architecture",                       "model_type"};
const Key kLayers        {"vieneu3.block_count",                        "num_hidden_layers"};
const Key kHidden        {"vieneu3.embedding_length",                   "hidden_size"};
const Key kHeads         {"vieneu3.attention.head_count",               "num_attention_heads"};
const Key kKvHeads       {"vieneu3.attention.head_count_kv",            "num_key_value_heads"};
const Key kHeadDim       {"vieneu3.attention.key_length",               "head_dim"};
const Key kFf            {"vieneu3.feed_forward_length",                "intermediate_size"};
const Key kRopeTheta     {"vieneu3.rope.freq_base",                     "rope_theta"};
const Key kRmsEps        {"vieneu3.attention.layer_norm_rms_epsilon",   "rms_norm_eps"};
const Key kLocalLayers   {"vieneu3.acoustic.block_count",               "local_num_hidden_layers"};
const Key kLocalHeads    {"vieneu3.acoustic.attention.head_count",      "local_num_attention_heads"};
const Key kLocalFf       {"vieneu3.acoustic.feed_forward_length",       "local_intermediate_size"};
const Key kTextVocab     {"vieneu3.vocab_size",                         "text_vocab_size"};
const Key kAudioVocab    {"vieneu3.audio_vocab_size",                   "audio_vocab_size"};
const Key kNvq           {"vieneu3.codebook_count",                     "n_vq"};
const Key kSpeakerDim    {"vieneu3.speaker_embedding_length",           "speaker_embedding_dim"};
const Key kPromptStart   {"vieneu3.token.text_prompt_start",            "text_prompt_start_token_id"};
const Key kPromptEnd     {"vieneu3.token.text_prompt_end",              "text_prompt_end_token_id"};
const Key kSpeechStart   {"vieneu3.token.speech_start",                 "speech_generation_start_token_id"};
const Key kSpeechEnd     {"vieneu3.token.speech_end",                   "speech_generation_end_token_id"};
const Key kAudioPad      {"vieneu3.token.audio_pad",                    "audio_pad_token_id"};
const Key kStyles        {"vieneu3.styles",                             "style_labels"}; // "name:id"

#define CODEC "speech_tokenizer/config.json:"
const Key kCodecType     {nullptr,                                      CODEC "model_type"};
const Key kSampleRate    {"vieneu3.codec.sample_rate",                  CODEC "sample_rate"};
const Key kFrameSamples  {"vieneu3.codec.frame_length",                 CODEC "downsample_rate"};
const Key kChannels      {"vieneu3.codec.channel_count",                CODEC "number_channels"};
const Key kCodeDim       {"vieneu3.codec.code_dim",                     CODEC "code_dim"};
const Key kQuantizer     {"vieneu3.codec.quantizer",                    CODEC "quantizer_kwargs.quantizer_type"};
const Key kQuantizers    {"vieneu3.codebook_count",                     CODEC "quantizer_kwargs.num_quantizers"};
const Key kRvqDim        {"vieneu3.codec.rvq_dim",                      CODEC "quantizer_kwargs.rvq_dim"};
const Key kCodebookDim   {"vieneu3.codec.codebook_dim",                 CODEC "quantizer_kwargs.codebook_dim"};
const Key kCodebookSize  {"vieneu3.codec.codebook_size",                CODEC "quantizer_kwargs.codebook_size"};
const Key kFirstPatch    {"vieneu3.codec.patch",                        CODEC "decoder_kwargs.0.patch_size"};
const Key kStageCount    {"vieneu3.codec.stage_count",                  nullptr}; // safetensors: decoder_kwargs
#undef CODEC

// tokenizer: GGUF as llama.cpp writes a BPE vocabulary; tokenizer.json in the folder
const Key kTokens        {"tokenizer.ggml.tokens",                      "tokenizer.json:model.vocab"};
const Key kMerges        {"tokenizer.ggml.merges",                      nullptr}; // pairs in tokenizer.json

constexpr const char * kArchGguf = "vieneu3";
constexpr const char * kArchHf   = "vieneu_v3";

// The key of one codec stage: vieneu3.codec.stage.<s>.<gguf>, or in decoder_kwargs, a
// Transformer at 2s+1 and the PatchedPretransform after it at 2s+2.
struct StageKey {
    std::string gguf, hf;
    StageKey(size_t s, const char * g, const char * h, bool patch = false)
        : gguf("vieneu3.codec.stage." + std::to_string(s) + "." + g),
          hf(std::string("speech_tokenizer/config.json:decoder_kwargs.") + std::to_string(2 * s + (patch ? 2 : 1)) + "." + h) {}
    Key key() const { return {gguf.c_str(), hf.c_str()}; }
};

std::runtime_error bad(const ModelLoader & ml, const std::string & why) {
    return std::runtime_error("vieneu-3-turbo-tts-streaming: " + ml.path() + ": " + why);
}

bool matches(const ModelLoader & ml) {
    return ml.get_str(kArch, "") == (ml.format() == Format::GGUF ? kArchGguf : kArchHf);
}

// The codec's decoder: a PatchedPretransform, then a (Transformer, PatchedPretransform)
// pair per stage. Only causal layer_norm transformers with RoPE and no gating exist in
// the code; the GGUF holds no other (the converter refuses them).
void load_codec_stages(const ModelLoader & ml, Params & p) {
    const bool gguf = ml.format() == Format::GGUF;
    size_t n = 0;
    if (gguf) {
        n = ml.get_u32(kStageCount);
    } else {
        while (ml.get_str(StageKey(n, "", "module_type").key(), "") == "Transformer") ++n;
    }
    if (n == 0) throw bad(ml, "the codec decoder has no transformer stage");
    for (size_t s = 0; s < n; ++s) {
        if (!gguf) {
            if (!ml.get_bool(StageKey(s, "", "causal").key()) ||
                ml.get_str(StageKey(s, "", "norm").key()) != "layer_norm" ||
                ml.get_str(StageKey(s, "", "gating").key()) != "none" ||
                ml.get_str(StageKey(s, "", "positional_embedding").key()) != "rope" ||
                ml.get_str(StageKey(s, "", "module_type", true).key()) != "PatchedPretransform") {
                throw bad(ml, "codec stage " + std::to_string(s) +
                              ": only causal layer_norm transformers with rope and no gating, each followed by a patch");
            }
        }
        CodecStage st;
        st.input_dim  = ml.get_u32(StageKey(s, "input_length", "input_dimension").key());
        st.output_dim = ml.get_u32(StageKey(s, "output_length", "output_dimension").key());
        st.n_layers   = ml.get_u32(StageKey(s, "block_count", "num_layers").key());
        st.context_s  = ml.get_f32(StageKey(s, "context_seconds", "context_duration").key());
        st.patch      = ml.get_u32(StageKey(s, "patch", "patch_size", true).key());
        const uint32_t d  = ml.get_u32(StageKey(s, "embedding_length", "d_model").key());
        const uint32_t ff = ml.get_u32(StageKey(s, "feed_forward_length", "dim_feedforward").key());
        const uint32_t h  = ml.get_u32(StageKey(s, "attention.head_count", "num_heads").key());
        if (s > 0 && (d != p.codec_d_model || ff != p.codec_ff || h != p.codec_heads)) {
            throw bad(ml, "codec stage " + std::to_string(s) + " has another d_model, feed-forward or head count");
        }
        p.codec_d_model = d;
        p.codec_ff      = ff;
        p.codec_heads   = h;
        p.codec_stages.push_back(st);
    }
}

Params load_params(const ModelLoader & ml) {
    Params p;
    p.hidden       = ml.get_u32(kHidden);
    p.n_layers     = ml.get_u32(kLayers);
    p.n_heads      = ml.get_u32(kHeads);
    p.n_kv_heads   = ml.get_u32(kKvHeads);
    p.head_dim     = ml.get_u32(kHeadDim);
    p.ff           = ml.get_u32(kFf);
    p.rope_theta   = ml.get_f32(kRopeTheta);
    p.rms_eps      = ml.get_f32(kRmsEps);
    p.local_layers = ml.get_u32(kLocalLayers);
    p.local_heads  = ml.get_u32(kLocalHeads);
    p.local_ff     = ml.get_u32(kLocalFf);
    p.text_vocab   = ml.get_u32(kTextVocab);
    p.audio_vocab  = ml.get_u32(kAudioVocab);
    p.n_vq         = ml.get_u32(kNvq);
    p.speaker_dim  = ml.get_u32(kSpeakerDim);
    p.text_prompt_start = int32_t(ml.get_u32(kPromptStart));
    p.text_prompt_end   = int32_t(ml.get_u32(kPromptEnd));
    p.speech_start      = int32_t(ml.get_u32(kSpeechStart));
    p.speech_end        = int32_t(ml.get_u32(kSpeechEnd));
    p.audio_pad         = int32_t(ml.get_u32(kAudioPad));
    for (const auto & [name, id] : ml.get_str_int_map(kStyles)) p.styles[name] = int32_t(id);

    if (ml.format() == Format::Safetensors && ml.get_str(kCodecType, "") != "moss-audio-tokenizer") {
        throw bad(ml, "speech_tokenizer/config.json is not a moss-audio-tokenizer config");
    }
    if (ml.get_str(kQuantizer) != "rlfq") throw bad(ml, "only the rlfq quantizer is supported");
    if (ml.get_u32(kQuantizers) != p.n_vq) throw bad(ml, "the codec has another number of codebooks than n_vq");
    p.sample_rate       = ml.get_u32(kSampleRate);
    p.samples_per_frame = ml.get_u32(kFrameSamples);
    p.channels          = ml.get_u32(kChannels);
    p.code_dim          = ml.get_u32(kCodeDim);
    p.rvq_dim           = ml.get_u32(kRvqDim);
    p.codebook_dim      = ml.get_u32(kCodebookDim);
    p.codebook_size     = ml.get_u32(kCodebookSize);
    p.first_patch       = ml.get_u32(kFirstPatch);
    load_codec_stages(ml, p);

    if (p.hidden == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.n_heads % p.n_kv_heads != 0 || p.local_heads == 0 ||
        p.hidden % p.local_heads != 0 || p.n_vq == 0 || p.codec_heads == 0 || p.codec_d_model % p.codec_heads != 0) {
        throw bad(ml, "inconsistent head counts");
    }
    return p;
}

Vocab load_vocab(const ModelLoader & ml) {
    Vocab v;
    v.tokens = ml.get_str_array(kTokens); // tokenizer.json's {token: id}, in id order
    if (ml.format() == Format::GGUF) {
        v.merges = ml.get_str_array(kMerges);
        return v;
    }
    // tokenizer.json keeps the merges as pairs, which Key does not read
    namespace fs = std::filesystem;
    const fs::path dir = fs::is_directory(ml.path()) ? fs::path(ml.path()) : fs::path(ml.path()).parent_path();
    std::ifstream in(dir / "tokenizer.json");
    try {
        for (const auto & m : nlohmann::json::parse(in).at("model").at("merges")) {
            v.merges.push_back(m.is_string() ? m.get<std::string>() : m.at(0).get<std::string>() + " " + m.at(1).get<std::string>());
        }
    } catch (const nlohmann::json::exception & e) {
        throw bad(ml, "tokenizer.json merges: " + std::string(e.what()));
    }
    return v;
}

// The original tensor names -> the GGUF names. The codec's decoder stages are modules 1,
// 3, 5, ... of decoder_kwargs, stage 0, 1, 2, ... here.
void rename_safetensors(ModelLoader & ml, const Params & p) {
    std::vector<ModelLoader::NameRule> rules = {
        {R"(^text_embeddings\.)", "token_embd."},
        {R"(^audio_embeddings\.)", "audio_embd."},
        {R"(^semantic_backbone\.layers\.)", "blk."},
        {R"(^semantic_backbone\.norm\.)", "output_norm."},
        {R"(\.input_layernorm\.)", ".attn_norm."},
        {R"(\.post_attention_layernorm\.)", ".ffn_norm."},
        {R"(\.self_attn\.q_proj\.)", ".attn_q."},
        {R"(\.self_attn\.k_proj\.)", ".attn_k."},
        {R"(\.self_attn\.v_proj\.)", ".attn_v."},
        {R"(\.self_attn\.o_proj\.)", ".attn_output."},
        {R"(\.self_attn\.q_norm\.)", ".attn_q_norm."},
        {R"(\.self_attn\.k_norm\.)", ".attn_k_norm."},
        {R"(\.mlp\.gate_proj\.)", ".ffn_gate."},
        {R"(\.mlp\.up_proj\.)", ".ffn_up."},
        {R"(\.mlp\.down_proj\.)", ".ffn_down."},
        {R"(^acoustic_decoder\.layers\.)", "acoustic.blk."},
        {R"(^acoustic_decoder\.norm\.)", "acoustic.norm."},
        {R"(^acoustic_decoder\.slot_pos_emb\.)", "acoustic.slot_pos."},
        {R"(^(acoustic\.blk\.\d+)\.norm1\.)", "$1.attn_norm."},
        {R"(^(acoustic\.blk\.\d+)\.norm2\.)", "$1.ffn_norm."},
        {R"(\.attn\.qkv\.)", ".attn_qkv."},
        {R"(\.attn\.o_proj\.)", ".attn_output."},
        {R"(\.attn\.q_norm\.)", ".attn_q_norm."},
        {R"(\.attn\.k_norm\.)", ".attn_k_norm."},
        {R"(\.ff_gate\.)", ".ffn_gate."},
        {R"(\.ff_up\.)", ".ffn_up."},
        {R"(\.ff_down\.)", ".ffn_down."},
        {R"(^xvec_proj\.0\.)", "spk_proj."},
        {R"(^xvec_proj\.1\.)", "spk_norm."},
        // codec
        {R"(^quantizer\.quantizers\.(\d+)\.codebook\.)", "codec.vq.$1.codebook."},
        {R"(^quantizer\.quantizers\.(\d+)\.out_proj\.)", "codec.vq.$1.out."},
        {R"(^quantizer\.quantizers\.(\d+)\.in_proj\.)", "codec.vq.$1.in."},
        {R"(^quantizer\.output_proj\.)", "codec.vq_out."},
        {R"(^quantizer\.input_proj\.)", "codec.vq_in."},
        {R"(\.parametrizations\.weight\.original0$)", ".weight_g"},
        {R"(\.parametrizations\.weight\.original1$)", ".weight_v"},
        {R"(^encoder\.)", "codec.enc."},
    };
    std::deque<std::string> stage_rules; // NameRule points into these
    for (size_t s = 0; s < p.codec_stages.size(); ++s) {
        stage_rules.push_back("^decoder\\." + std::to_string(2 * s + 1) + "\\.");
        stage_rules.push_back("codec.dec." + std::to_string(s) + ".");
        rules.push_back({stage_rules[stage_rules.size() - 2].c_str(), stage_rules.back().c_str()});
    }
    for (const auto & rule : std::vector<ModelLoader::NameRule>{
             {R"(^(codec\.dec\.\d+)\.input_proj\.)", "$1.in."},
             {R"(^(codec\.dec\.\d+)\.output_proj\.)", "$1.out."},
             {R"(^(codec\.dec\.\d+)\.transformer\.layers\.)", "$1.blk."},
             {R"(^(codec\.dec\.\d+\.blk\.\d+)\.norm1\.)", "$1.attn_norm."},
             {R"(^(codec\.dec\.\d+\.blk\.\d+)\.norm2\.)", "$1.ffn_norm."},
             {R"(\.self_attn\.in_proj\.)", ".attn_qkv."},
             {R"(\.self_attn\.out_proj\.)", ".attn_output."},
             {R"(\.ffn\.0\.)", ".ffn_up."},
             {R"(\.ffn\.2\.)", ".ffn_down."},
             {R"(\.layer_scale_1\.scale$)", ".attn_scale"},
             {R"(\.layer_scale_2\.scale$)", ".ffn_scale"},
         }) {
        rules.push_back(rule);
    }
    ml.rename(Format::Safetensors, rules);
}

} // namespace

// The tensors under their GGUF names, in ggml order: a PyTorch [out, in] weight is {in, out}.
ModelWeights ModelWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t H = p.hidden, hd = p.head_dim, kv = int64_t(p.n_kv_heads) * p.head_dim, q = int64_t(p.n_heads) * p.head_dim;
    const auto num = [](size_t i) { return std::to_string(i); };
    ModelWeights w;
    w.text_embd = ml.require("token_embd.weight", {H, p.text_vocab});
    for (uint32_t i = 0; i < p.n_vq; ++i) w.audio_embd.push_back(ml.require("audio_embd." + num(i) + ".weight", {H, p.audio_vocab}));
    for (uint32_t l = 0; l < p.n_layers; ++l) {
        const std::string n = "blk." + num(l) + ".";
        LayerWeights L;
        L.attn_norm = ml.require(n + "attn_norm.weight", {H});
        L.ffn_norm  = ml.require(n + "ffn_norm.weight", {H});
        L.q      = ml.require(n + "attn_q.weight", {H, q});
        L.k      = ml.require(n + "attn_k.weight", {H, kv});
        L.v      = ml.require(n + "attn_v.weight", {H, kv});
        L.o      = ml.require(n + "attn_output.weight", {q, H});
        L.q_norm = ml.require(n + "attn_q_norm.weight", {hd});
        L.k_norm = ml.require(n + "attn_k_norm.weight", {hd});
        L.gate   = ml.require(n + "ffn_gate.weight", {H, p.ff});
        L.up     = ml.require(n + "ffn_up.weight", {H, p.ff});
        L.down   = ml.require(n + "ffn_down.weight", {p.ff, H});
        w.backbone.push_back(L);
    }
    w.backbone_norm = ml.require("output_norm.weight", {H});

    const int64_t lhd = H / p.local_heads;
    for (uint32_t l = 0; l < p.local_layers; ++l) {
        const std::string n = "acoustic.blk." + num(l) + ".";
        LayerWeights L;
        L.attn_norm = ml.require(n + "attn_norm.weight", {H});
        L.ffn_norm  = ml.require(n + "ffn_norm.weight", {H});
        L.qkv    = ml.require(n + "attn_qkv.weight", {H, 3 * H});
        L.o      = ml.require(n + "attn_output.weight", {H, H});
        L.q_norm = ml.require(n + "attn_q_norm.weight", {lhd});
        L.k_norm = ml.require(n + "attn_k_norm.weight", {lhd});
        L.gate   = ml.require(n + "ffn_gate.weight", {H, p.local_ff});
        L.up     = ml.require(n + "ffn_up.weight", {H, p.local_ff});
        L.down   = ml.require(n + "ffn_down.weight", {p.local_ff, H});
        w.acoustic.push_back(L);
    }
    w.acoustic_norm = ml.require("acoustic.norm.weight", {H});
    w.slot_pos      = ml.require("acoustic.slot_pos.weight", {H, int64_t(p.n_vq) + 1});
    w.xvec_w      = ml.require("spk_proj.weight", {p.speaker_dim, H});
    w.xvec_b      = ml.require("spk_proj.bias", {H});
    w.xvec_norm_w = ml.require("spk_norm.weight", {H});
    w.xvec_norm_b = ml.require("spk_norm.bias", {H});

    // Codec decoder. The original quantizer's 1x1 convolutions keep PyTorch's weight norm
    // (weight_g, weight_v): folded here into w = g v / |v| per output, as the converter does.
    auto weight_norm = [&](const std::string & n, int64_t in, int64_t out) {
        if (ml.format() == Format::GGUF) return ml.require(n + ".weight", {in, out});
        const std::vector<float> g = ml.read_host(n + ".weight_g", {1, 1, out});
        const std::vector<float> v = ml.read_host(n + ".weight_v", {1, in, out});
        std::vector<float> folded(v.size());
        for (int64_t o = 0; o < out; ++o) {
            double norm = 0;
            for (int64_t i = 0; i < in; ++i) norm += double(v[size_t(o * in + i)]) * v[size_t(o * in + i)];
            const double s = norm > 0 ? double(g[size_t(o)]) / std::sqrt(norm) : 0.0;
            for (int64_t i = 0; i < in; ++i) folded[size_t(o * in + i)] = float(v[size_t(o * in + i)] * s);
        }
        return ml.computed(n + ".weight", {in, out}, std::move(folded));
    };
    for (uint32_t i = 0; i < p.n_vq; ++i) {
        const std::string n = "codec.vq." + num(i) + ".";
        w.codebooks.push_back(ml.require(n + "codebook.weight", {p.codebook_dim, p.codebook_size}));
        w.rvq_out_w.push_back(weight_norm(n + "out", p.codebook_dim, p.rvq_dim));
        w.rvq_out_b.push_back(ml.require(n + "out.bias", {p.rvq_dim}));
    }
    w.quant_out_w = weight_norm("codec.vq_out", p.rvq_dim, p.code_dim);
    w.quant_out_b = ml.require("codec.vq_out.bias", {p.code_dim});
    // encoding only: the codec's encoder and the quantizer's input projections
    // TODO: voice cloning from reference audio needs them
    ml.ignore_prefix("codec.enc.");
    ml.ignore_prefix("codec.vq_in.");
    for (uint32_t i = 0; i < p.n_vq; ++i) ml.ignore_prefix("codec.vq." + num(i) + ".in.");

    const int64_t D = p.codec_d_model;
    for (size_t s = 0; s < p.codec_stages.size(); ++s) {
        const CodecStage & st = p.codec_stages[s];
        const std::string n = "codec.dec." + num(s) + ".";
        CodecStageWeights S;
        S.input_proj  = ml.require(n + "in.weight", {st.input_dim, D});
        S.output_proj = ml.require(n + "out.weight", {D, st.output_dim});
        for (uint32_t l = 0; l < st.n_layers; ++l) {
            const std::string ln = n + "blk." + num(l) + ".";
            CodecLayerWeights L;
            L.norm1_w  = ml.require(ln + "attn_norm.weight", {D});
            L.norm1_b  = ml.require(ln + "attn_norm.bias", {D});
            L.norm2_w  = ml.require(ln + "ffn_norm.weight", {D});
            L.norm2_b  = ml.require(ln + "ffn_norm.bias", {D});
            L.in_proj  = ml.require(ln + "attn_qkv.weight", {D, 3 * D});
            L.out_proj = ml.require(ln + "attn_output.weight", {D, D});
            L.ffn_up   = ml.require(ln + "ffn_up.weight", {D, p.codec_ff});
            L.ffn_down = ml.require(ln + "ffn_down.weight", {p.codec_ff, D});
            L.scale1   = ml.require(ln + "attn_scale", {D});
            L.scale2   = ml.require(ln + "ffn_scale", {D});
            S.layers.push_back(L);
        }
        w.codec.push_back(std::move(S));
    }
    return w;
}

namespace {

//
// stage runners
//

// Whole requests: text in, the prompt tokens of each chunk out.
class PreprocessingModelRunner : public ModelRunner {
public:
    explicit PreprocessingModelRunner(const Shared & s) : frontend_(s) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            StagePayload tokens;
            tokens.tokens = frontend_.tokenize(inputs[i].text);
            out.push_back({batch.items[i].id, std::move(tokens), false});
        }
        return out;
    }

private:
    Frontend frontend_;
};

// Prefill items: the prompt into the KV cache of item.slot. Decode items: one frame of
// n_vq codes each.
class TtsEngineModelRunner : public ModelRunner {
public:
    explicit TtsEngineModelRunner(const Shared & s) : engine_(s) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        for (const auto & item : batch.items) {
            if (item.phase == Phase::Prefill && item.pos == 0) engine_.reset_slot(item.slot);
        }
        const std::vector<std::vector<int32_t>> frames = engine_.forward(batch, inputs);
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const auto & item = batch.items[i];
            if (item.phase == Phase::Prefill) {
                out.push_back({item.id, {}, false});
            } else if (frames[i].empty()) {
                out.push_back({item.id, {}, true}); // end of speech: the vocoder gets the close
            } else {
                StagePayload codes;
                codes.tokens = frames[i];
                out.push_back({item.id, std::move(codes), false});
            }
        }
        return out;
    }

private:
    Engine engine_;
};

// Frames of codes in, PCM out; item.slot holds the codec's attention context.
class VocoderModelRunner : public ModelRunner {
public:
    explicit VocoderModelRunner(const Shared & s) : codec_(s) {}

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) { // TODO: every slot in one graph
            const auto & item = batch.items[i];
            if (item.pos == 0) codec_.reset_slot(item.slot);
            StagePayload audio;
            audio.pcm = codec_.forward(item.slot, inputs[i].tokens);
            out.push_back({item.id, std::move(audio), false});
        }
        return out;
    }

private:
    Codec codec_;
};

//
// model
//

class VieNeu : public Model {
public:
    VieNeu(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        s_.p     = load_params(ml);
        s_.vocab = load_vocab(ml);
        if (device) {
            if (ml.format() == Format::Safetensors) rename_safetensors(ml, s_.p);
            s_.w     = ModelWeights::declare(ml, s_.p);
            weights_ = ml.load(device);
        }
    }

    const char * arch() const override { return "vieneu-3-turbo-tts-streaming"; }
    Task         task() const override { return Task::TTS; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }

    std::string describe() const override {
        const Params & p = s_.p;
        uint32_t codec_layers = 0;
        for (const CodecStage & st : p.codec_stages) codec_layers += st.n_layers;
        std::string out = "backbone " + std::to_string(p.n_layers) + " layers, d_model " + std::to_string(p.hidden) +
                          "; acoustic decoder " + std::to_string(p.local_layers) + " layer, " + std::to_string(p.n_vq) +
                          " codebooks of " + std::to_string(p.audio_vocab) + " per " +
                          std::to_string(1000 * p.samples_per_frame / p.sample_rate) + " ms frame; codec " +
                          std::to_string(p.codec_stages.size()) + " stages, " + std::to_string(codec_layers) +
                          " layers, " + std::to_string(p.sample_rate / 1000) + " kHz; " + std::to_string(n_tensors_) +
                          " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        const int64_t frame = s_.p.n_vq;     // units of the vocoder's input: codes, n_vq per frame
        SchedulerParams pre;                 // units: text bytes in, prompt tokens out
        SchedulerParams tts;                 // units: prompt tokens in, codes out
        tts.max_slots      = 16;             // as the reference server: 16 listeners at once
        tts.max_batch_seqs = 16;
        SchedulerParams voc;                 // units: codes in, PCM samples out
        voc.first_chunk = 2 * frame;         // the first audio after two frames (160 ms)
        voc.chunk       = 4 * frame;         // then four frames (320 ms) per step
        return {{
            {"preprocessing", SchedulerKind::Simple,           pre, "tts_engine"},
            {"tts_engine",    SchedulerKind::Omni,             tts, "vocoder"},
            {"vocoder",       SchedulerKind::StreamingVocoder, voc, ""},
        }};
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "preprocessing") return std::make_unique<PreprocessingModelRunner>(s_);
        if (stage.name == "tts_engine")    return std::make_unique<TtsEngineModelRunner>(s_);
        if (stage.name == "vocoder")       return std::make_unique<VocoderModelRunner>(s_);
        throw std::invalid_argument("vieneu-3-turbo-tts-streaming has no stage " + stage.name);
    }

private:
    Shared                   s_;
    std::unique_ptr<Weights> weights_;
    size_t                   n_tensors_;
};

} // namespace
} // namespace vieneu_3_turbo_tts_streaming

std::unique_ptr<Model> load_vieneu_3_turbo_tts_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    if (!vieneu_3_turbo_tts_streaming::matches(ml)) return nullptr;
    return std::make_unique<vieneu_3_turbo_tts_streaming::VieNeu>(ml, device);
}

} // namespace vwedjat
