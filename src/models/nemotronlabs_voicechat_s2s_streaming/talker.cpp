// The speech generator (the checkpoint's tts_model.tts_model), the network of the `talker`
// stage: per frame, the LLM's text token and the audio codes of the frame before in, the
// frame's audio codes out.
//
// The codes before a frame are embedded (the sum of their codebook rows, through embed_code)
// and the text token is a row of a table computed once (its characters through an attention
// block, plus what kind of token it is). The two are fused into the backbone's input twice:
// with the text, and with a learned "no text" in its place. The backbone, attention and
// gated-MLP blocks over the conversation so far with the voice prompt in front, gives a
// hidden state for each. The frame's codebooks are then filled in passes: a mixture head
// reads the two hidden states plus the embedding of the codes chosen so far, a component is
// drawn on the host, its mean and noise give a latent, and the pass's codebooks quantize
// that one after the other, each the residual of the one before.

#include "models/nemotronlabs_voicechat_s2s_streaming/nemotronlabs_voicechat_s2s_streaming.hpp"

#include "core/graph.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model_runner.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vwedjat::nemotronlabs_voicechat_s2s_streaming {

namespace {

// added to the score of a position a conversation does not have yet
constexpr float kMasked = -1e30f;

// The attention of a call reads the first n positions of its conversations' caches, n the
// next of these sizes that holds the longest one: a graph per size, not per length.
constexpr int64_t kMinContext = 64;

// A frame's codebooks are filled over this many steps of a fixed schedule; those that fill none are no pass.
constexpr int kIterations = 8;

// Characters a graph of the subword table reads: tokens of one length, as many as fit.
constexpr int64_t kTableChars = 8192;

constexpr uint64_t kTableKey     = uint64_t(1) << 62;
constexpr uint64_t kVoiceKey     = kTableKey | 1; // writes the voice prompt's keys and values into a slot
constexpr uint64_t kVoiceReadKey = kTableKey | 2; // reads them, once
uint64_t frame_key(int64_t N, int64_t n_ctx) { return (uint64_t(n_ctx) << 16) | uint64_t(N); }
uint64_t pass_key(int64_t N, size_t pass) { return (uint64_t(1) << 61) | (uint64_t(pass) << 16) | uint64_t(N); }

std::string name_of(int slot) { return "slot " + std::to_string(slot); }

// Every position of a row for all the blocks: the voice prompt's, then a frame's each. A head's
// keys lie a position after the other and its values a dimension after the other, which is how
// the products of the scores and of the mix read them.
KVGroupConfig backbone_history(const Params & p, int max_positions) {
    KVGroupConfig c;
    c.name     = "backbone";
    c.history  = KVHistory::Append;
    c.n_layers = p.tts_layers;
    c.n_heads  = p.tts_heads;
    c.head_dim = p.tts_head_dim;
    c.capacity = int64_t(p.voice_positions) + max_positions;
    c.type     = p.kv_cache_type;
    c.k_layout = KVLayout::DimFirst;
    c.v_layout = KVLayout::PositionFirst;
    return c;
}

// A weight's floats.
std::vector<float> floats(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32) {
        throw std::runtime_error(std::string(kName) + ": tensor " + t->name + " is " + ggml_type_name(t->type) + ", expected f32");
    }
    std::vector<float> v(size_t(ggml_nelements(t)));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

void set(ggml_tensor * t, const void * data) { ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t)); }

template <class T>
void get(const ggml_tensor * t, std::vector<T> & out) {
    out.resize(ggml_nbytes(t) / sizeof(T));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
}

// The codebooks each pass fills: before step i of kIterations,
// ceil(n * (1 - (i / kIterations)^e)^(1 / e)) are still empty, and a step fills down to the next count.
std::vector<int> schedule(uint32_t n_codebooks, float exponent) {
    std::vector<int> empty;
    for (int i = 0; i < kIterations; ++i) {
        const float rate = float(i) / float(kIterations);
        empty.push_back(int(std::ceil(std::pow(1.0f - std::pow(rate, exponent), 1.0f / exponent) * float(n_codebooks))));
    }
    empty.push_back(0);
    std::vector<int> passes;
    for (int i = 0; i < kIterations; ++i) {
        if (empty[size_t(i)] > empty[size_t(i) + 1]) passes.push_back(empty[size_t(i)] - empty[size_t(i) + 1]);
    }
    return passes;
}

// The mixture component of a frame's pass: the logits cut to the k largest or to the top p,
// then the largest of log_softmax + Gumbel noise from `uniform`, a draw a component.
int32_t pick(const float * logits, int64_t n, const TtsSampling & sampling, const float * uniform) {
    std::vector<int32_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return logits[a] < logits[b]; }); // the least likely first
    const float       top = logits[order.back()];
    std::vector<bool> kept(static_cast<size_t>(n), true);
    if (sampling.top_k > 0) {
        const float last = logits[order[size_t(n - sampling.top_k)]];
        for (int64_t i = 0; i < n; ++i) kept[size_t(i)] = logits[i] >= last;
    } else {
        // out go the least likely ones that together are at most 1 - top_p; the most likely one stays
        float sum = 0.0f;
        for (int64_t i = 0; i < n; ++i) sum += std::exp(logits[i] - top);
        float below = 0.0f;
        for (size_t i = 0; i + 1 < order.size(); ++i) {
            below += std::exp(logits[order[i]] - top) / sum;
            if (below <= 1.0f - sampling.top_p) kept[size_t(order[i])] = false;
        }
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        if (kept[size_t(i)]) sum += std::exp(logits[i] - top);
    }
    const float log_sum = top + std::log(sum);
    int32_t     best    = -1;
    float       most    = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        if (!kept[size_t(i)]) continue;
        const float gumbel = -std::log(-std::log(uniform[i] + 1e-8f) + 1e-8f);
        const float value  = (logits[i] - log_sum) + gumbel;
        if (best < 0 || value > most) {
            best = int32_t(i);
            most = value;
        }
    }
    return best;
}

// 24 bits of the generator in [0, 1), and a standard normal from two draws: the same
// sequence for a seed on every platform.
float uniform_of(std::mt19937_64 & rng) { return float(rng() >> 40) / 16777216.0f; }
float normal_of(std::mt19937_64 & rng) {
    const double u = (double(rng() >> 11) + 1.0) / 9007199254740992.0; // (0, 1]
    const double v = double(rng() >> 11) / 9007199254740992.0;
    return float(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

} // namespace

TtsTables tts_tables(const Shared & s) {
    if (!s.tokenizer) throw std::logic_error(std::string(kName) + ": the speech generator's tables without the tokenizer: the model was loaded without weights");
    TtsTables t;
    for (int32_t id = 0; id < int32_t(s.p.llm_vocab); ++id) {
        const std::string & bytes = s.tokenizer->token_bytes(id);
        if (s.tokenizer->token_id(bytes) == id) { // an added token: its characters are its text, not bytes of the vocabulary
            for (const char c : bytes) {
                if (c < 0x21 || c > 0x7E) {
                    throw std::runtime_error(std::string(kName) + ": token " + std::to_string(id) + " (" + bytes +
                                             ") is spelled with a character outside printable ASCII: its characters for the "
                                             "speech generator's subword encoder are not implemented");
                }
            }
        }
        t.token_bytes.push_back(bytes);
    }
    t.special_flags   = s.special_flags;
    t.is_continuation = s.is_continuation;
    t.bos_eos_pad     = s.bos_eos_pad;
    t.subword_pad     = s.subword_pad;
    t.silence_codes   = s.silence_codes;
    t.eos_id          = s.p.eos_id;
    t.pad_id          = s.p.pad_id;
    t.code_pad        = int32_t(s.control_codes.at(2));
    return t;
}

TtsWeights TtsWeights::declare(ModelLoader & ml, const Params & p) {
    const std::string tts = "tts_model.tts_model.";
    const int64_t d = p.tts_embd, ff = p.tts_ff, att = int64_t(p.tts_heads) * p.tts_head_dim;
    TtsWeights w;

    for (uint32_t i = 0; i < p.tts_layers; ++i) {
        const std::string pre = tts + "backbone.layers." + std::to_string(i) + ".";
        auto req = [&](const char * name, std::vector<int64_t> shape) { return ml.require(pre + name, shape); };
        TtsLayer L;
        L.att_norm      = req("input_layernorm.weight", {d});
        L.q             = req("self_attn.q_proj.weight", {d, att});
        L.k             = req("self_attn.k_proj.weight", {d, att});
        L.v             = req("self_attn.v_proj.weight", {d, att});
        L.o             = req("self_attn.o_proj.weight", {att, d});
        L.q_norm        = req("self_attn.q_norm.weight", {p.tts_head_dim});
        L.k_norm        = req("self_attn.k_norm.weight", {p.tts_head_dim});
        L.post_att_norm = req("post_attention_layernorm.weight", {d});
        L.ff_norm       = req("pre_feedforward_layernorm.weight", {d});
        L.gate          = req("mlp.gate_proj.weight", {d, ff});
        L.up            = req("mlp.up_proj.weight", {d, ff});
        L.down          = req("mlp.down_proj.weight", {ff, d});
        L.post_ff_norm  = req("post_feedforward_layernorm.weight", {d});
        w.layers.push_back(L);
    }
    w.norm = ml.require(tts + "backbone.norm.weight", {d});

    // subword encoder: one block, no per-head norms
    {
        const std::string sub = tts + "embed_subword.";
        const std::string pre = sub + "backbone.encoder.layers.0.";
        const int64_t s = p.sub_embd, sff = p.sub_ff, satt = int64_t(p.sub_heads) * p.sub_head_dim;
        auto req = [&](const char * name, std::vector<int64_t> shape) { return ml.require(pre + name, shape); };
        w.char_embed = ml.require(sub + "embed_tokens.weight", {s, p.sub_chars});
        TtsLayer & L = w.sub_layer;
        L.att_norm      = req("pre_self_attn_layernorm.weight", {s});
        L.q             = req("self_attn.q_proj.weight", {s, satt});
        L.k             = req("self_attn.k_proj.weight", {s, satt});
        L.v             = req("self_attn.v_proj.weight", {s, satt});
        L.o             = req("self_attn.o_proj.weight", {satt, s});
        L.post_att_norm = req("post_self_attn_layernorm.weight", {s});
        L.ff_norm       = req("pre_feedforward_layernorm.weight", {s});
        L.gate          = req("mlp.gate_proj.weight", {s, sff});
        L.up            = req("mlp.up_proj.weight", {s, sff});
        L.down          = req("mlp.down_proj.weight", {sff, s});
        L.post_ff_norm  = req("post_feedforward_layernorm.weight", {s});
        w.sub_norm    = ml.require(sub + "backbone.encoder.norm.weight", {s});
        w.sub_proj    = ml.require(sub + "proj_embedding.weight", {s, d});
        w.special_emb = ml.require(sub + "bos_eos_emb.special_emb.weight", {s, 3});
        w.cont_emb    = ml.require(sub + "subword_flag_emb.cont_emb.weight", {s, 2});
    }

    {
        const std::string pre = tts + "gated_fusion_audio_text.";
        w.fuse_audio_w = ml.require(pre + "audio_proj.weight", {d, d});
        w.fuse_audio_b = ml.require(pre + "audio_proj.bias", {d});
        w.fuse_text_w  = ml.require(pre + "text_proj.weight", {d, d});
        w.fuse_text_b  = ml.require(pre + "text_proj.bias", {d});
        w.fuse_gate    = ml.require(pre + "gate", {d});
        w.fuse_scale   = ml.require(pre + "residual_scale", {1});
        w.fuse_norm    = ml.require(pre + "final_norm.weight", {d});
    }

    {
        const std::string pre = tts + "mog_head.";
        const int64_t mff = p.mog_ff, k = p.mog_predictions, rank = p.mog_low_rank;
        for (uint32_t i = 0; i < p.mog_layers; ++i) {
            const std::string block = pre + "mlp_stack." + std::to_string(i) + ".";
            MogBlock B;
            B.pre_norm  = ml.require(block + "pre_norm.weight", {d});
            B.gate      = ml.require(block + "mlp.gate_proj.weight", {d, mff});
            B.up        = ml.require(block + "mlp.up_proj.weight", {d, mff});
            B.down      = ml.require(block + "mlp.down_proj.weight", {mff, d});
            B.post_norm = ml.require(block + "post_norm.weight", {d});
            w.mog.push_back(B);
        }
        w.mog_norm    = ml.require(pre + "mlp_stack." + std::to_string(p.mog_layers) + ".weight", {d});
        w.mog_logits  = ml.require(pre + "proj_logits.weight", {d, k});
        // a mean is low_mat times mog_low_rank coefficients, plus a part all the mixture shares
        w.mog_mus     = ml.require(pre + "proj_mus.weight", {d, k * rank});
        w.mog_logs    = ml.require(pre + "proj_logs.weight", {d, 1});
        w.mog_else    = ml.require(pre + "proj_else.weight", {d, p.latent});
        w.mog_low_mat = ml.require(pre + "low_mat", {rank, p.latent, k});
    }

    w.bos_emb    = ml.require(tts + "bos_emb", {d});
    w.null_emb   = ml.require(tts + "null_emb", {d});
    w.embed_code = ml.require(tts + "embed_code.weight", {p.latent, d});
    w.rvq_embs   = ml.require(tts + "rvq_embs", {p.latent, p.codebook_size, p.n_codebooks});
    w.voice      = ml.require("tts_model.audio_prompt_latents." + p.voice, {d, p.voice_positions});
    // maps a reference recording's latents to a voice prompt; the stored voices are already mapped
    ml.ignore_prefix(tts + "audio_prompt_projection_W");
    return w;
}

VoiceChatTalkerKVCachePool::VoiceChatTalkerKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots, int max_positions)
    : KVCachePool(std::string(kName) + " talker", device, 2 * max_slots, /*padding_slots =*/ 0, {backbone_history(p, max_positions)}) {}

VoiceChatTts::VoiceChatTts(const Params & p, const TtsWeights & w, const TtsTables & tables, GraphRunner & gr, int max_slots, int max_positions,
                           size_t graph_bytes)
    : p_(p), w_(w), gr_(gr), max_slots_(max_slots), max_positions_(max_positions), graph_bytes_(graph_bytes) {
    const std::string name = kName;
    if (max_slots < 1 || max_positions < 1) {
        throw std::logic_error(name + ": a speech generator of " + std::to_string(max_slots) + " slots and " + std::to_string(max_positions) +
                               " positions");
    }
    if (w.layers.size() != p.tts_layers || w.mog.size() != p.mog_layers) {
        throw std::logic_error(name + ": the speech generator has " + std::to_string(w.layers.size()) + " blocks of weights and " +
                               std::to_string(w.mog.size()) + " of its mixture head, tts_layers says " + std::to_string(p.tts_layers) +
                               " and mog_layers " + std::to_string(p.mog_layers));
    }
    const std::pair<const char *, uint32_t> needed[] = {
        {"tts_embd", p.tts_embd},         {"tts_heads", p.tts_heads},       {"tts_head_dim", p.tts_head_dim}, {"tts_ff", p.tts_ff},
        {"tts_global_every", p.tts_global_every}, {"sub_heads", p.sub_heads}, {"sub_head_dim", p.sub_head_dim}, {"sub_ff", p.sub_ff},
        {"sub_chars", p.sub_chars},       {"n_codebooks", p.n_codebooks},   {"codebook_size", p.codebook_size}, {"latent", p.latent},
        {"mog_predictions", p.mog_predictions}, {"mog_low_rank", p.mog_low_rank}, {"mog_ff", p.mog_ff}, {"llm_vocab", p.llm_vocab},
    };
    for (const auto & [what, value] : needed) {
        if (value == 0) throw std::logic_error(name + ": a speech generator with " + what + " = 0");
    }
    // The backbone's matrices can be BF16 (bf16_weight()); its norms, like every weight of the
    // layers around it, are float32.
    for (size_t l = 0; l < w.layers.size(); ++l) {
        const TtsLayer &  L     = w.layers[l];
        const std::string block = "speech generator block " + std::to_string(l) + ", ";
        const std::pair<ggml_tensor *, const char *> matrices[] = {{L.q, "q_proj"},       {L.k, "k_proj"},   {L.v, "v_proj"},    {L.o, "o_proj"},
                                                                   {L.gate, "gate_proj"}, {L.up, "up_proj"}, {L.down, "down_proj"}};
        for (const auto & [t, what] : matrices) check_matrix_type(t, block + what, gr.device());
        const std::pair<const ggml_tensor *, const char *> norms[] = {{L.att_norm, "input_layernorm"},
                                                                      {L.q_norm, "q_norm"},
                                                                      {L.k_norm, "k_norm"},
                                                                      {L.post_att_norm, "post_attention_layernorm"},
                                                                      {L.ff_norm, "pre_feedforward_layernorm"},
                                                                      {L.post_ff_norm, "post_feedforward_layernorm"}};
        for (const auto & [t, what] : norms) check_f32_type(t, block + what);
    }
    // rotary positions turn pairs of a head's channels; a token's flags are added to its embedding
    if (p.tts_head_dim % 2 != 0 || p.sub_head_dim % 2 != 0 || p.sub_embd != p.tts_embd) {
        throw std::logic_error(name + ": speech generator sizes do not fit: heads of " + std::to_string(p.tts_head_dim) + " and " +
                               std::to_string(p.sub_head_dim) + ", a subword encoder of " + std::to_string(p.sub_embd) + " for a backbone of " +
                               std::to_string(p.tts_embd));
    }
    // the last two positions of the voice prompt are the end of its text and the start of the speech
    if (p.voice_positions < 2) throw std::logic_error(name + ": a voice prompt of " + std::to_string(p.voice_positions) + " positions");
    if (uint64_t(max_positions) + p.voice_positions > p.tts_window) {
        throw NotImplemented(name + ": conversations of " + std::to_string(max_positions) + " frames after a voice prompt of " +
                             std::to_string(p.voice_positions) + ": the speech generator's attention looks back " +
                             std::to_string(p.tts_window) + " positions, and a window is not implemented");
    }
    const int64_t vocab = p.llm_vocab, n_cb = p.n_codebooks, cs = p.codebook_size, d = p.tts_embd;
    auto in_table = [&](const char * what, int64_t id, size_t size) {
        if (id < 0 || size_t(id) >= size) {
            throw std::logic_error(name + ": the speech generator's " + what + " " + std::to_string(id) + " outside its table of " +
                                   std::to_string(size));
        }
    };
    if (tables.token_bytes.size() != size_t(vocab) || tables.silence_codes.size() != size_t(n_cb)) {
        throw std::logic_error(name + ": the speech generator is given " + std::to_string(tables.token_bytes.size()) + " tokens and " +
                               std::to_string(tables.silence_codes.size()) + " silence codes, expected " + std::to_string(vocab) + " and " +
                               std::to_string(n_cb));
    }
    in_table("flag pad index", tables.bos_eos_pad, tables.special_flags.size());
    in_table("continuation pad index", tables.subword_pad, tables.is_continuation.size());
    for (const int64_t flag : tables.special_flags) in_table("token flag", flag, 3);
    for (const int64_t flag : tables.is_continuation) in_table("continuation flag", flag, 2);
    for (const int64_t code : tables.silence_codes) in_table("silence code", code, size_t(cs));
    in_table("EOS token", tables.eos_id, size_t(vocab));
    in_table("PAD token", tables.pad_id, size_t(vocab));
    if (tables.code_pad < cs) {
        throw std::logic_error(name + ": \"no code\" is " + std::to_string(tables.code_pad) + ", a code of the codebooks' " + std::to_string(cs));
    }
    silence_.assign(tables.silence_codes.begin(), tables.silence_codes.end());
    eos_id_   = tables.eos_id;
    code_pad_ = tables.code_pad;
    // ggml's GELU on the CPU reads a table of half-precision values
    precise_gelu_   = ggml_backend_dev_type(gr.device()) == GGML_BACKEND_DEVICE_TYPE_CPU;
    pass_codebooks_ = schedule(p.n_codebooks, p.exponent);

    // every norm multiplies by 1 + its weight
    std::vector<const ggml_tensor *> norms = {w.norm, w.sub_norm, w.fuse_norm, w.mog_norm, w.sub_layer.att_norm, w.sub_layer.post_att_norm,
                                             w.sub_layer.ff_norm, w.sub_layer.post_ff_norm};
    for (const TtsLayer & L : w.layers) norms.insert(norms.end(), {L.att_norm, L.q_norm, L.k_norm, L.post_att_norm, L.ff_norm, L.post_ff_norm});
    for (const MogBlock & B : w.mog) norms.insert(norms.end(), {B.pre_norm, B.post_norm});

    const ggml_init_params params = {ggml_tensor_overhead() * (norms.size() + 3 + 2 * size_t(p.tts_layers)), nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    for (const ggml_tensor * t : norms) gain_[t] = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, t->ne[0]);
    fuse_audio_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, d);
    fuse_text_  = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, d);
    code_norms_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, cs, n_cb);
    for (uint32_t l = 0; l < p.tts_layers; ++l) {
        voice_k_.push_back(ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, p.tts_head_dim, p.tts_heads, p.voice_positions, 2));
        voice_v_.push_back(ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, p.tts_head_dim, p.tts_heads, p.voice_positions, 2));
    }
    buf_        = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(gr.device()));
    if (!buf_) {
        ggml_free(ctx_);
        throw std::runtime_error(name + ": cannot allocate the speech generator's tables on " + ggml_backend_dev_name(gr.device()));
    }
    try {
        ggml_backend_buffer_clear(buf_, 0);
        kv_ = std::make_unique<VoiceChatTalkerKVCachePool>(p, gr.device(), max_slots, max_positions);
        for (const auto & [weight, gain] : gain_) {
            std::vector<float> v = floats(weight);
            for (float & x : v) x = 1.0f + x;
            set(gain, v.data());
        }
        {
            auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
            std::vector<float> gate = floats(w.fuse_gate), rest(gate.size());
            for (size_t i = 0; i < gate.size(); ++i) {
                gate[i] = sigmoid(gate[i]);
                rest[i] = 1.0f - gate[i];
            }
            set(fuse_audio_, gate.data());
            set(fuse_text_, rest.data());
            fuse_scale_ = sigmoid(floats(w.fuse_scale)[0]);
        }
        {
            const std::vector<float> rows = floats(w.rvq_embs);
            const size_t             latent = p.latent;
            std::vector<float>       squares(size_t(cs * n_cb));
            for (size_t r = 0; r < squares.size(); ++r) {
                float sum = 0.0f;
                for (size_t i = 0; i < latent; ++i) sum += rows[r * latent + i] * rows[r * latent + i];
                squares[r] = sum;
            }
            set(code_norms_, squares.data());
        }
        null_        = floats(w.null_emb);
        cont_emb_    = floats(w.cont_emb);
        special_emb_ = floats(w.special_emb);
        last_codes_.assign(size_t(max_slots), std::vector<int32_t>(size_t(n_cb), code_pad_));
        rng_.resize(size_t(max_slots));
        compute_table(tables);
        compute_voice(tables);
        // slot 0 has the prompt as its own frames left it; the other slots get it written
        for (int slot = 1; slot < max_slots; ++slot) start_with_voice(slot);
        for (std::mt19937_64 & rng : rng_) rng.seed(0);
    } catch (...) {
        release_graphs();
        ggml_backend_buffer_free(buf_);
        ggml_free(ctx_);
        throw;
    }
}

VoiceChatTts::~VoiceChatTts() {
    release_graphs();
    ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

void VoiceChatTts::release_graphs() {
    for (const auto & graph : frame_graphs_) gr_.release(graph.first);
    for (const auto & graph : pass_graphs_) gr_.release(graph.first);
    gr_.release(kTableKey);
    gr_.release(kVoiceKey);
    gr_.release(kVoiceReadKey);
    frame_graphs_.clear();
    pass_graphs_.clear();
}

void VoiceChatTts::check_slot(int slot) const {
    if (slot < 0 || slot >= max_slots_) {
        throw std::logic_error(std::string(kName) + ": " + name_of(slot) + " outside the speech generator's " + std::to_string(max_slots_) +
                               " slots");
    }
}

void VoiceChatTts::reset_slot(int slot, uint64_t seed) {
    check_slot(slot);
    start_with_voice(slot);
    last_codes_[size_t(slot)].assign(p_.n_codebooks, code_pad_);
    rng_[size_t(slot)].seed(seed);
}

// The slot's two rows are emptied, and the voice prompt's keys and values written where a
// conversation starts: one graph for all the blocks, as a frame writes its own. They are on the
// device already, so a new conversation costs no transfer.
void VoiceChatTts::start_with_voice(int slot) {
    const Params & p = p_;
    const int64_t V = p.voice_positions;
    const std::vector<int> rows = {kv_->row(slot, 0), kv_->row(slot, 1)};
    for (const int row : rows) kv_->reset(row);

    VoiceGraph & g = voice_graph_;
    if (!g.gf || g.generation != gr_.generation(kVoiceKey)) {
        ggml_context * ctx = gr_.begin(kVoiceKey, 64 + 16 * size_t(p.tts_layers));
        g      = VoiceGraph{};
        g.next = kv_->write_rows(ctx, kv_->kSelf, 2, V);
        std::vector<ggml_tensor *> stores;
        for (uint32_t l = 0; l < p.tts_layers; ++l) {
            const KVPair now = kv_->write(ctx, g.next, int(l), {voice_k_[l], voice_v_[l]});
            stores.push_back(now.k);
            stores.push_back(now.v);
        }
        g.gf = gr_.graph(stores.back());
        for (ggml_tensor * t : stores) ggml_build_forward_expand(g.gf, t);
        gr_.alloc(g.gf);
        g.generation = gr_.generation(kVoiceKey);
    }
    kv_->set_rows(g.next, rows);
    gr_.compute(g.gf);
    for (const int row : rows) kv_->commit(kv_->kSelf, row, V);
}

// A conversation's two rows are written together: the one with its text counts for both.
int64_t VoiceChatTts::length(int slot) const { return kv_->length(kv_->kSelf, kv_->row(slot, 0)); }

int VoiceChatTts::positions(int slot) const {
    check_slot(slot);
    return int(length(slot) - int64_t(p_.voice_positions));
}

//
// graph pieces
//

ggml_tensor * VoiceChatTts::norm(ggml_context * ctx, ggml_tensor * x, const ggml_tensor * weight, float eps) const {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), gain_.at(weight));
}

// GELU with tanh: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).
ggml_tensor * VoiceChatTts::gelu(ggml_context * ctx, ggml_tensor * x) const {
    if (!precise_gelu_) return ggml_gelu(ctx, x);
    ggml_tensor * inner = ggml_add(ctx, x, ggml_scale(ctx, ggml_mul(ctx, ggml_sqr(ctx, x), x), 0.044715f));
    ggml_tensor * t     = ggml_tanh(ctx, ggml_scale(ctx, inner, 0.7978845608028654f));
    return ggml_mul(ctx, ggml_scale(ctx, x, 0.5f), ggml_scale_bias(ctx, t, 1.0f, 1.0f));
}

ggml_tensor * VoiceChatTts::mlp(ggml_context * ctx, ggml_tensor * x, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down) const {
    return ggml_mul_mat(ctx, down, ggml_mul(ctx, gelu(ctx, ggml_mul_mat(ctx, gate, x)), ggml_mul_mat(ctx, up, x)));
}

// Attention of a backbone block: each column, a position of a conversation with its text or
// without, over the positions its row of the cache has up to it. Queries and keys are
// normalized per head and turned by their position.
ggml_tensor * VoiceChatTts::attention(ggml_context * ctx, uint32_t layer, ggml_tensor * x, const Graph & g, int64_t columns,
                                      std::vector<ggml_tensor *> & stores) const {
    const TtsLayer & L = w_.layers[layer];
    const int64_t hd = p_.tts_head_dim, H = p_.tts_heads, att = hd * H, C = columns;
    const float   base = (layer + 1) % p_.tts_global_every == 0 ? kTtsRopeGlobalBase : kTtsRopeLocalBase;
    auto turned = [&](ggml_tensor * t, const ggml_tensor * weight) { // [att, C] -> [hd, H, C]
        t = norm(ctx, ggml_reshape_3d(ctx, t, hd, H, C), weight, kTtsNormEpsValue);
        return ggml_rope_ext(ctx, t, g.pos, nullptr, int(hd), GGML_ROPE_TYPE_NEOX, 0, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };
    ggml_tensor * q = turned(ggml_mul_mat(ctx, L.q, x), L.q_norm);
    // the positions go into the cache first, then the columns' first n_ctx are read as they lie:
    // [hd, n_ctx, H, C] keys and [n_ctx, hd, H, C] values
    const KVPair now = kv_->write(ctx, g.next, int(layer), {turned(ggml_mul_mat(ctx, L.k, x), L.k_norm), ggml_mul_mat(ctx, L.v, x)});
    stores.push_back(now.k);
    stores.push_back(now.v);
    const KVPair all = kv_->read(ctx, g.past, now);

    ggml_tensor * scores = ggml_scale(ctx, ggml_mul_mat(ctx, all.k, ggml_reshape_4d(ctx, q, hd, 1, H, C)), 1.0f / std::sqrt(kTtsAttnScalarValue));
    scores = ggml_soft_max(ctx, ggml_add(ctx, scores, g.mask));                                   // [n_ctx, 1, H, C]
    return ggml_mul_mat(ctx, L.o, ggml_reshape_2d(ctx, ggml_mul_mat(ctx, all.v, scores), att, C));
}

// The mixture head on the hidden states of N frames with their text (the first N columns)
// and without: what the frame's components are scored from, and their logits.
void VoiceChatTts::mog_head(ggml_context * ctx, ggml_tensor * x, int64_t N, Graph & g) const {
    for (const MogBlock & B : w_.mog) {
        x = ggml_add(ctx, x, norm(ctx, mlp(ctx, norm(ctx, x, B.pre_norm, p_.mog_eps), B.gate, B.up, B.down), B.post_norm, p_.mog_eps));
    }
    x = norm(ctx, x, w_.mog_norm, p_.mog_eps);
    ggml_tensor * with    = ggml_view_2d(ctx, x, p_.tts_embd, N, x->nb[1], 0);
    ggml_tensor * without = ggml_view_2d(ctx, x, p_.tts_embd, N, x->nb[1], size_t(N) * x->nb[1]);
    g.g      = ggml_add(ctx, with, ggml_mul(ctx, ggml_sub(ctx, with, without), g.guidance));
    g.logits = ggml_mul_mat(ctx, w_.mog_logits, g.g); // [mog_predictions, N]
}

// The graph of a frame of N conversations whose attention reads n_ctx positions: the
// backbone, and the mixture head before any of the frame's codes is chosen.
void VoiceChatTts::build_frame(int64_t N, int64_t n_ctx, uint64_t key) {
    const Params & p = p_;
    const int64_t d = p.tts_embd, latent = p.latent, n_cb = p.n_codebooks, C = 2 * N;
    ggml_context * ctx = gr_.begin(key, 1024 + 96 * size_t(p.tts_layers));
    Graph g;
    g.code_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_cb * N);
    g.code_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_cb, 1, N);
    g.extra     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, N);
    g.text      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, C);
    g.pos       = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, C);
    g.past      = kv_->read_rows(ctx, kv_->kSelf, C, n_ctx);
    g.next      = kv_->write_rows(ctx, kv_->kSelf, C, 1);
    g.mask      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_ctx, 1, 1, C);
    g.guidance  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    for (ggml_tensor * t : {g.code_rows, g.code_mask, g.extra, g.text, g.pos, g.mask, g.guidance}) ggml_set_input(t);

    // the codes before the frame: the sum of their rows, "no code" adding nothing
    ggml_tensor * e = ggml_get_rows(ctx, ggml_reshape_2d(ctx, w_.rvq_embs, latent, int64_t(p.codebook_size) * n_cb), g.code_rows);
    e = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, e, latent, n_cb, N), 1, 0, 2, 3)); // [n_cb, latent, N]
    e = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, e, g.code_mask)), latent, N);
    ggml_tensor * audio = ggml_add(ctx, ggml_mul_mat(ctx, w_.embed_code, e), g.extra);            // [d, N]

    // fused with the frame's text, and with "no text"
    audio = ggml_add(ctx, ggml_mul_mat(ctx, w_.fuse_audio_w, ggml_scale(ctx, audio, 1.0f / float(n_cb))), w_.fuse_audio_b);
    audio = ggml_mul(ctx, audio, fuse_audio_);
    ggml_tensor * text = ggml_mul(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w_.fuse_text_w, g.text), w_.fuse_text_b), fuse_text_);
    ggml_tensor * x    = ggml_scale(ctx, ggml_add(ctx, ggml_concat(ctx, audio, audio, 1), text), fuse_scale_);
    x    = norm(ctx, x, w_.fuse_norm, kTtsNormEpsValue);                                          // [d, C]
    g.in = x;

    std::vector<ggml_tensor *> stores; // what the graph writes into the conversations' caches
    for (uint32_t l = 0; l < p.tts_layers; ++l) {
        const TtsLayer & L = w_.layers[l];
        ggml_tensor * h = attention(ctx, l, norm(ctx, x, L.att_norm, kTtsNormEpsValue), g, C, stores);
        x = ggml_add(ctx, x, norm(ctx, h, L.post_att_norm, kTtsNormEpsValue));
        h = mlp(ctx, norm(ctx, x, L.ff_norm, kTtsNormEpsValue), L.gate, L.up, L.down);
        x = ggml_add(ctx, x, norm(ctx, h, L.post_ff_norm, kTtsNormEpsValue));
    }
    g.hidden = norm(ctx, x, w_.norm, kTtsNormEpsValue);
    mog_head(ctx, g.hidden, N, g);

    for (ggml_tensor * t : {g.in, g.hidden, g.g, g.logits}) ggml_set_output(t);
    g.gf = gr_.graph(g.logits);
    for (ggml_tensor * t : {g.in, g.hidden, g.g}) ggml_build_forward_expand(g.gf, t);
    for (ggml_tensor * t : stores) ggml_build_forward_expand(g.gf, t);
    gr_.alloc(g.gf);
    g.generation       = gr_.generation(key);
    frame_graphs_[key] = std::move(g);

    // every shape keeps its memory: give back that of the shapes used longest ago
    for (;;) {
        size_t total  = 0;
        auto   oldest = frame_graphs_.end();
        for (auto it = frame_graphs_.begin(); it != frame_graphs_.end(); ++it) {
            total += gr_.bytes(it->first);
            if (it->first != key && (oldest == frame_graphs_.end() || it->second.used < oldest->second.used)) oldest = it;
        }
        if (total <= graph_bytes_ || oldest == frame_graphs_.end()) break;
        gr_.release(oldest->first);
        frame_graphs_.erase(oldest);
    }
}

// The graph of a pass of N frames: the latent of each from its drawn component, the pass's
// codebooks on it one after the other and, for the pass after, the mixture head on the
// hidden states plus the embedding of every code chosen so far.
void VoiceChatTts::build_pass(int64_t N, size_t pass, uint64_t key) {
    const Params & p = p_;
    const int64_t d = p.tts_embd, latent = p.latent, cs = p.codebook_size, K = p.mog_predictions, rank = p.mog_low_rank;
    const int64_t first = std::accumulate(pass_codebooks_.begin(), pass_codebooks_.begin() + std::ptrdiff_t(pass), int64_t(0));
    const int64_t count = pass_codebooks_[pass];
    const bool    more  = pass + 1 < pass_codebooks_.size();
    ggml_context * ctx = gr_.begin(key, 1024 + 16 * size_t(count) + 32 * size_t(p.mog_layers));
    Graph g;
    g.g_in      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, N);
    g.component = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    g.normal    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, N);
    g.noise     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    if (more) { // what the pass after reads: the rows chosen so far, the hidden states
        g.acc_in    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, N);
        g.hidden_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 2 * N);
        g.guidance  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    }
    for (ggml_tensor * t : {g.g_in, g.component, g.normal, g.noise, g.acc_in, g.hidden_in, g.guidance}) {
        if (t) ggml_set_input(t);
    }

    // the component's mean: its matrix times its mog_low_rank coefficients, each a product with g
    ggml_tensor * mus = ggml_reshape_3d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, w_.mog_mus, d * rank, K), g.component), d, rank, N);
    ggml_tensor * low = ggml_reshape_3d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, w_.mog_low_mat, rank * latent, K), g.component), rank, latent, N);
    ggml_tensor * mu  = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, low, ggml_mul_mat(ctx, mus, ggml_reshape_3d(ctx, g.g_in, d, 1, N))), latent, N);
    ggml_tensor * std = ggml_exp(ctx, ggml_clamp(ctx, ggml_mul_mat(ctx, w_.mog_logs, g.g_in), p.mog_min_log_std, std::numeric_limits<float>::max()));
    g.z = ggml_add(ctx, ggml_add(ctx, ggml_mul(ctx, mu, std), ggml_mul_mat(ctx, w_.mog_else, g.g_in)),
                   ggml_mul(ctx, ggml_mul(ctx, g.normal, std), g.noise));

    // each codebook takes the row nearest to what the ones before left: the smallest |row|^2 - 2 row . r
    ggml_tensor * r = g.z, * acc = g.acc_in; // an input no node reads gets no memory: no sum of the rows in the last pass
    for (int64_t c = first; c < first + count; ++c) {
        ggml_tensor * rows    = ggml_view_2d(ctx, w_.rvq_embs, latent, cs, w_.rvq_embs->nb[1], size_t(c) * w_.rvq_embs->nb[2]);
        ggml_tensor * squares = ggml_view_1d(ctx, code_norms_, cs, size_t(c) * code_norms_->nb[1]);
        ggml_tensor * code    = ggml_argmax(ctx, ggml_sub(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, rows, r), 2.0f), squares));
        ggml_tensor * row     = ggml_get_rows(ctx, rows, code);
        r = ggml_sub(ctx, r, row);
        if (more) acc = ggml_add(ctx, acc, row);
        g.codes.push_back(code);
    }
    g.acc = acc;
    if (more) {
        ggml_tensor * chosen = ggml_mul_mat(ctx, w_.embed_code, acc); // [d, N]
        mog_head(ctx, ggml_add(ctx, g.hidden_in, ggml_concat(ctx, chosen, chosen, 1)), N, g);
    }

    std::vector<ggml_tensor *> outputs = g.codes;
    outputs.push_back(g.z);
    if (more) outputs.insert(outputs.end(), {g.acc, g.g, g.logits});
    for (ggml_tensor * t : outputs) ggml_set_output(t);
    g.gf = gr_.graph(outputs.back());
    for (ggml_tensor * t : outputs) ggml_build_forward_expand(g.gf, t);
    gr_.alloc(g.gf);
    g.generation      = gr_.generation(key);
    pass_graphs_[key] = std::move(g);
}

// A frame graph with its inputs set, computed: a column pair an item. The positions are in the
// rows once it returns, and are the conversations' once the caller commits them.
VoiceChatTts::Graph & VoiceChatTts::run_frame(const std::vector<Frame> & frames, float guidance) {
    const Params & p = p_;
    const int64_t N = int64_t(frames.size()), P = int64_t(p.voice_positions) + max_positions_;
    const size_t  d = p.tts_embd, n_cb = p.n_codebooks, cs = p.codebook_size, n = frames.size(), columns = 2 * n;
    int64_t longest = 0;
    for (const Frame & f : frames) longest = std::max(longest, length(f.slot) + 1);
    int64_t n_ctx = kMinContext;
    while (n_ctx < longest) n_ctx *= 2;
    n_ctx = std::min(n_ctx, P);
    const uint64_t key = frame_key(N, n_ctx);
    {
        const auto it = frame_graphs_.find(key);
        if (it == frame_graphs_.end() || it->second.generation != gr_.generation(key)) build_frame(N, n_ctx, key);
    }
    Graph & g = frame_graphs_.at(key);
    g.used    = ++calls_;

    const size_t         cells = columns * size_t(n_ctx);
    std::vector<int32_t> code_rows(n_cb * n), pos(columns);
    std::vector<int>     rows(columns);
    std::vector<float>   code_mask(n_cb * n), extra(d * n, 0.0f), text(d * columns), mask(cells, kMasked);
    for (size_t i = 0; i < n; ++i) {
        const Frame & f        = frames[i];
        const int64_t position = length(f.slot);
        for (size_t c = 0; c < n_cb; ++c) {
            const bool none = f.codes[c] == code_pad_;
            code_rows[i * n_cb + c] = int32_t(c * cs) + (none ? 0 : f.codes[c]);
            code_mask[i * n_cb + c] = none ? 0.0f : 1.0f;
        }
        if (f.extra) std::copy(f.extra, f.extra + d, extra.begin() + std::ptrdiff_t(i * d));
        std::copy(f.text, f.text + d, text.begin() + std::ptrdiff_t(i * d));
        std::copy(null_.begin(), null_.end(), text.begin() + std::ptrdiff_t((n + i) * d));
        for (size_t r = 0; r < 2; ++r) { // with the text, without
            const size_t col = r * n + i;
            pos[col]  = int32_t(position);
            rows[col] = kv_->row(f.slot, int(r));
            for (int64_t j = 0; j <= position; ++j) mask[col * size_t(n_ctx) + size_t(j)] = 0.0f; // its own and the ones before
        }
    }
    // every input, every call: the graph's memory is reused once an input has been consumed
    set(g.code_rows, code_rows.data());
    set(g.code_mask, code_mask.data());
    set(g.extra, extra.data());
    set(g.text, text.data());
    set(g.pos, pos.data());
    set(g.mask, mask.data());
    set(g.guidance, &guidance);
    kv_->set_rows(g.past, rows);
    kv_->set_rows(g.next, rows);
    gr_.compute(g.gf);
    return g;
}

// What a token's kind adds to its embedding: whether it continues a word, and its flag.
std::vector<float> VoiceChatTts::flags_of(const TtsTables & tables, int64_t id) const {
    const size_t d = p_.tts_embd;
    const size_t c = size_t(tables.is_continuation[size_t(std::min(id, tables.subword_pad))]);
    const size_t f = size_t(tables.special_flags[size_t(std::min(id, tables.bos_eos_pad))]);
    std::vector<float> v(d);
    for (size_t i = 0; i < d; ++i) v[i] = cont_emb_[c * d + i] + special_emb_[f * d + i];
    return v;
}

// The embedding of every text token: its characters through the subword encoder's block,
// their mean projected, plus the token's flags. A character is a byte here: the alphabet is
// the vocabulary's tokens of one, in the order of their ids, and the bytes outside it are
// dropped. The row after the last token is the padding token's: one padding character.
void VoiceChatTts::compute_table(const TtsTables & tables) {
    const Params & p = p_;
    const int64_t vocab = p.llm_vocab, d = p.tts_embd, s = p.sub_embd, hd = p.sub_head_dim, H = p.sub_heads, satt = hd * H;
    int32_t char_of[256];
    std::fill(std::begin(char_of), std::end(char_of), -1);
    int32_t n_chars = 0;
    for (const std::string & bytes : tables.token_bytes) {
        if (bytes.size() == 1 && char_of[static_cast<unsigned char>(bytes[0])] < 0) char_of[static_cast<unsigned char>(bytes[0])] = n_chars++;
    }
    if (int64_t(n_chars) + 1 != int64_t(p.sub_chars)) {
        throw std::runtime_error(std::string(kName) + ": the tokenizer has " + std::to_string(n_chars) +
                                 " tokens of one character, the speech generator's subword encoder embeds " +
                                 std::to_string(p.sub_chars) + " with its padding one");
    }
    std::vector<std::vector<int32_t>>        chars(size_t(vocab) + 1);
    std::map<size_t, std::vector<int64_t>>   by_length; // tokens of as many characters
    for (int64_t id = 0; id <= vocab; ++id) {
        std::vector<int32_t> & c = chars[size_t(id)];
        if (id == vocab) {
            c.push_back(n_chars);
        } else {
            for (const char byte : tables.token_bytes[size_t(id)]) {
                if (char_of[static_cast<unsigned char>(byte)] >= 0) c.push_back(char_of[static_cast<unsigned char>(byte)]);
            }
        }
        if (!c.empty()) by_length[c.size()].push_back(id);
    }

    table_.assign((size_t(vocab) + 1) * size_t(d), 0.0f); // a token without a character: nothing but its flags
    const TtsLayer & S = w_.sub_layer;
    for (const auto & [length, ids] : by_length) {
        const int64_t L = int64_t(length), B = std::min<int64_t>(int64_t(ids.size()), std::max<int64_t>(1, kTableChars / L));
        ggml_context * ctx   = gr_.begin(kTableKey, 256);
        ggml_tensor * tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L * B);
        ggml_tensor * pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
        ggml_set_input(tokens);
        ggml_set_input(pos);
        ggml_tensor * x = ggml_scale(ctx, ggml_get_rows(ctx, w_.char_embed, tokens), std::sqrt(float(s))); // [s, L * B]
        // every character of a token looks at all of them
        ggml_tensor * h = norm(ctx, x, S.att_norm, kTtsNormEpsValue);
        auto turned = [&](ggml_tensor * t) {
            t = ggml_rope_ext(ctx, ggml_reshape_4d(ctx, t, hd, H, L, B), pos, nullptr, int(hd), GGML_ROPE_TYPE_NEOX, 0, kSubRopeBase, 1.0f, 0.0f,
                              1.0f, 0.0f, 0.0f);
            return ggml_cont(ctx, ggml_permute(ctx, t, 0, 2, 1, 3)); // [hd, L, H, B]
        };
        ggml_tensor * q = turned(ggml_mul_mat(ctx, S.q, h)), * k = turned(ggml_mul_mat(ctx, S.k, h));
        ggml_tensor * v = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, S.v, h), hd, H, L, B), 1, 2, 0, 3)); // [L, hd, H, B]
        // The block's config caps the scores (attn_logit_softcapping); the attention the model
        // is run with does not apply it, and with it a row is up to 6e-2 from the model's.
        ggml_tensor * scores = ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.0f / std::sqrt(kTtsAttnScalarValue));
        scores = ggml_soft_max(ctx, scores);                                                       // [L keys, L queries, H, B]
        h = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, scores), 0, 2, 1, 3));           // [hd, H, L, B]
        h = ggml_mul_mat(ctx, S.o, ggml_reshape_2d(ctx, h, satt, L * B));
        x = ggml_add(ctx, x, norm(ctx, h, S.post_att_norm, kTtsNormEpsValue));
        h = mlp(ctx, norm(ctx, x, S.ff_norm, kTtsNormEpsValue), S.gate, S.up, S.down);
        x = ggml_add(ctx, x, norm(ctx, h, S.post_ff_norm, kTtsNormEpsValue));
        x = norm(ctx, x, w_.sub_norm, kTtsNormEpsValue);
        // the mean over the token's characters
        x = ggml_mean(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, x, s, L, B), 1, 0, 2, 3))); // [1, s, B]
        ggml_tensor * out = ggml_mul_mat(ctx, w_.sub_proj, ggml_reshape_2d(ctx, x, s, B));                   // [d, B]
        ggml_set_output(out);
        ggml_cgraph * gf = gr_.graph(out);
        gr_.alloc(gf);

        std::vector<int32_t> positions(length), batch(length * size_t(B));
        std::iota(positions.begin(), positions.end(), 0);
        std::vector<float> rows;
        for (size_t at = 0; at < ids.size(); at += size_t(B)) {
            for (size_t b = 0; b < size_t(B); ++b) { // the last batch repeats its first token
                const std::vector<int32_t> & c = chars[size_t(ids[at + b < ids.size() ? at + b : at])];
                std::copy(c.begin(), c.end(), batch.begin() + std::ptrdiff_t(b * length));
            }
            set(tokens, batch.data());
            set(pos, positions.data());
            gr_.compute(gf);
            get(out, rows);
            for (size_t b = 0; b < size_t(B) && at + b < ids.size(); ++b) {
                std::copy(rows.begin() + std::ptrdiff_t(b * size_t(d)), rows.begin() + std::ptrdiff_t((b + 1) * size_t(d)),
                          table_.begin() + std::ptrdiff_t(size_t(ids[at + b]) * size_t(d)));
            }
        }
        gr_.release(kTableKey);
    }
    for (int64_t id = 0; id <= vocab; ++id) {
        const std::vector<float> flags = flags_of(tables, id);
        for (size_t i = 0; i < size_t(d); ++i) table_[size_t(id) * size_t(d) + i] += flags[i];
    }
}

// The voice prompt, a position a call in slot 0: the stored latents on the audio side, then
// the embedding of a frame of silence plus the "speech starts" embedding at the last
// position; on the text side the PAD token's flags, then the PAD token and </s> at the last
// two. Its keys and values start every conversation.
void VoiceChatTts::compute_voice(const TtsTables & tables) {
    const Params & p = p_;
    const size_t d = p.tts_embd, V = p.voice_positions;
    const std::vector<float>   latents = floats(w_.voice), start = floats(w_.bos_emb), flags = flags_of(tables, tables.pad_id);
    const std::vector<int32_t> none(p.n_codebooks, code_pad_);
    voice_in_.assign(2 * V * d, 0.0f);
    voice_hidden_.assign(2 * V * d, 0.0f);
    std::vector<float> in, hidden;
    for (size_t q = 0; q < V; ++q) {
        Frame f;
        f.slot     = 0;
        f.codes    = q + 1 == V ? silence_.data() : none.data();
        f.extra    = q + 1 == V ? start.data() : latents.data() + q * d;
        f.text     = q + 2 < V ? flags.data() : table_.data() + size_t(q + 1 == V ? tables.eos_id : tables.pad_id) * d;
        const Graph & g = run_frame({f}, 0.0f);
        get(g.in, in);
        get(g.hidden, hidden);
        for (size_t r = 0; r < 2; ++r) {
            std::copy(in.begin() + std::ptrdiff_t(r * d), in.begin() + std::ptrdiff_t((r + 1) * d), voice_in_.begin() + std::ptrdiff_t((r * V + q) * d));
            std::copy(hidden.begin() + std::ptrdiff_t(r * d), hidden.begin() + std::ptrdiff_t((r + 1) * d),
                      voice_hidden_.begin() + std::ptrdiff_t((r * V + q) * d));
            kv_->commit(kv_->kSelf, kv_->row(0, int(r)), 1);
        }
    }

    // The keys and values those calls left in slot 0, kept in the order a write takes them:
    // a position's heads, a position after the other.
    const std::vector<int> rows = {kv_->row(0, 0), kv_->row(0, 1)};
    ggml_context *         ctx  = gr_.begin(kVoiceReadKey, 64 + 32 * size_t(p.tts_layers));
    const KVReadRows       past = kv_->read_rows(ctx, kv_->kSelf, 2, int64_t(V));
    std::vector<ggml_tensor *> k, v;
    for (uint32_t l = 0; l < p.tts_layers; ++l) {
        const KVPair kv = kv_->read(ctx, past, kv_->state(kv_->kSelf, int(l)));  // [hd, V, H, 2] and [V, hd, H, 2]
        k.push_back(ggml_cont(ctx, ggml_permute(ctx, kv.k, 0, 2, 1, 3)));        // [hd, H, V, 2]
        v.push_back(ggml_cont(ctx, ggml_permute(ctx, kv.v, 2, 0, 1, 3)));
        ggml_set_output(k.back());
        ggml_set_output(v.back());
    }
    ggml_cgraph * gf = gr_.graph(k.front());
    for (ggml_tensor * t : k) ggml_build_forward_expand(gf, t);
    for (ggml_tensor * t : v) ggml_build_forward_expand(gf, t);
    gr_.alloc(gf);
    kv_->set_rows(past, rows);
    gr_.compute(gf);
    std::vector<float> host;
    for (uint32_t l = 0; l < p.tts_layers; ++l) {
        get(k[l], host);
        set(voice_k_[l], host.data());
        get(v[l], host);
        set(voice_v_[l], host.data());
    }
    gr_.release(kVoiceReadKey);
}

void VoiceChatTts::step(const std::vector<TtsInput> & items, const TtsSampling & sampling, std::vector<int32_t> & codes) {
    metrics::Span span("tts");
    const Params & p = p_;
    const std::string name = kName;
    const size_t n = items.size(), d = p.tts_embd, n_cb = p.n_codebooks, K = p.mog_predictions, latent = p.latent;
    const size_t passes = pass_codebooks_.size();
    if (n < 1 || n > size_t(max_slots_)) {
        throw std::logic_error(name + ": a speech generator call of " + std::to_string(n) + " items, it has " + std::to_string(max_slots_) + " slots");
    }
    // everything is checked before anything is written
    if (!(sampling.guidance >= 0.0f) || !std::isfinite(sampling.guidance) || !(sampling.noise_scale >= 0.0f) ||
        !std::isfinite(sampling.noise_scale) || sampling.top_k < 0 || sampling.top_k > int64_t(K) ||
        (sampling.top_k == 0 && !(sampling.top_p > 0.0f && sampling.top_p <= 1.0f))) {
        throw std::logic_error(name + ": speech generator sampling with guidance " + std::to_string(sampling.guidance) + ", top_k " +
                               std::to_string(sampling.top_k) + " of " + std::to_string(K) + " components, top_p " +
                               std::to_string(sampling.top_p) + ", noise scale " + std::to_string(sampling.noise_scale));
    }
    std::vector<bool> taken(size_t(max_slots_), false);
    for (const TtsInput & item : items) {
        check_slot(item.slot);
        if (taken[size_t(item.slot)]) throw std::logic_error(name + ": " + name_of(item.slot) + " is in the speech generator call twice");
        taken[size_t(item.slot)] = true;
        if (item.text < 0 || item.text >= int64_t(p.llm_vocab)) {
            throw std::logic_error(name + ": text token " + std::to_string(item.text) + " for " + name_of(item.slot) +
                                   ", the vocabulary has " + std::to_string(p.llm_vocab));
        }
        if ((item.uniform == nullptr) != (item.normal == nullptr)) {
            throw std::logic_error(name + ": " + name_of(item.slot) + " is given " + (item.uniform ? "uniform" : "normal") +
                                   " draws without the " + (item.uniform ? "normal" : "uniform") + " ones");
        }
        for (size_t c = 0; item.prev_codes && c < n_cb; ++c) {
            const int32_t code = item.prev_codes[c];
            if ((code < 0 || code >= int64_t(p.codebook_size)) && code != code_pad_) {
                throw std::logic_error(name + ": code " + std::to_string(code) + " of codebook " + std::to_string(c) + " for " +
                                       name_of(item.slot) + ", a codebook has " + std::to_string(p.codebook_size) + " codes and no code is " +
                                       std::to_string(code_pad_));
            }
        }
    }
    for (const TtsInput & item : items) {
        if (positions(item.slot) >= max_positions_) {
            throw std::runtime_error(name + ": the conversation in " + name_of(item.slot) + " has " + std::to_string(positions(item.slot)) +
                                     " frames, the speech generator keeps " + std::to_string(max_positions_));
        }
    }

    // the codes before each frame: a frame of silence when its text token ends a turn
    std::vector<Frame> frames(n);
    for (size_t i = 0; i < n; ++i) {
        const TtsInput & item = items[i];
        frames[i].slot     = item.slot;
        frames[i].codes    = item.text == eos_id_ ? silence_.data() : item.prev_codes ? item.prev_codes : last_codes_[size_t(item.slot)].data();
        frames[i].text     = table_.data() + size_t(item.text) * d;
    }
    std::vector<float> hidden, g_now, logits, columns;
    {
        const Graph & g = run_frame(frames, sampling.guidance);
        get(g.hidden, hidden);
        get(g.g, g_now);
        get(g.logits, logits);
        if (taps_) {
            // a graph's columns are the frames with their text, then without; a tap's rows are a frame's two
            auto by_item = [&](const std::vector<float> & from, std::vector<float> & to) {
                to.resize(2 * n * d);
                for (size_t i = 0; i < n; ++i) {
                    for (size_t r = 0; r < 2; ++r) {
                        std::copy(from.begin() + std::ptrdiff_t((r * n + i) * d), from.begin() + std::ptrdiff_t((r * n + i + 1) * d),
                                  to.begin() + std::ptrdiff_t((2 * i + r) * d));
                    }
                }
            };
            get(g.in, columns);
            by_item(columns, tap_in_);
            by_item(hidden, tap_hidden_);
            tap_logits_.assign(n * passes * K, 0.0f);
            tap_z_.assign(n * passes * latent, 0.0f);
        }
    }

    codes.assign(n * n_cb, 0);
    std::vector<float>   acc(latent * n, 0.0f), normal(latent * n), uniform(K), z;
    std::vector<int32_t> component(n), chosen;
    size_t first = 0;
    for (size_t pass = 0; pass < passes; ++pass) {
        const bool more = pass + 1 < passes;
        // No component can be chosen among logits that are no numbers, and a choice of none
        // would be read as a row of the mixture.
        for (size_t i = 0; i < n * K; ++i) {
            if (!std::isfinite(logits[i])) {
                throw std::runtime_error(name + ": logit " + std::to_string(i % K) + " of the mixture for " + name_of(items[i / K].slot) +
                                         " is " + std::to_string(logits[i]) + " in pass " + std::to_string(pass) + " with guidance " +
                                         std::to_string(sampling.guidance) + ": the frame is lost, reset the slot");
            }
        }
        for (size_t i = 0; i < n; ++i) {
            const TtsInput & item = items[i];
            const float *    u    = item.uniform ? item.uniform + pass * K : uniform.data();
            if (item.uniform) {
                std::copy(item.normal + pass * latent, item.normal + (pass + 1) * latent, normal.begin() + std::ptrdiff_t(i * latent));
            } else {
                std::mt19937_64 & rng = rng_[size_t(item.slot)];
                for (float & x : uniform) x = uniform_of(rng);
                for (size_t j = 0; j < latent; ++j) normal[i * latent + j] = normal_of(rng);
            }
            component[i] = pick(logits.data() + i * K, int64_t(K), sampling, u);
            if (taps_) std::copy(logits.begin() + std::ptrdiff_t(i * K), logits.begin() + std::ptrdiff_t((i + 1) * K), tap_logits_.begin() + std::ptrdiff_t((i * passes + pass) * K));
        }
        const uint64_t key = pass_key(int64_t(n), pass);
        {
            const auto it = pass_graphs_.find(key);
            if (it == pass_graphs_.end() || it->second.generation != gr_.generation(key)) build_pass(int64_t(n), pass, key);
        }
        const Graph & g = pass_graphs_.at(key);
        set(g.g_in, g_now.data());
        set(g.component, component.data());
        set(g.normal, normal.data());
        set(g.noise, &sampling.noise_scale);
        if (more) {
            set(g.acc_in, acc.data());
            set(g.hidden_in, hidden.data());
            set(g.guidance, &sampling.guidance);
        }
        gr_.compute(g.gf);
        for (size_t c = 0; c < g.codes.size(); ++c) {
            get(g.codes[c], chosen);
            for (size_t i = 0; i < n; ++i) codes[i * n_cb + first + c] = chosen[i];
        }
        first += g.codes.size();
        if (taps_) {
            get(g.z, z);
            for (size_t i = 0; i < n; ++i) {
                std::copy(z.begin() + std::ptrdiff_t(i * latent), z.begin() + std::ptrdiff_t((i + 1) * latent),
                          tap_z_.begin() + std::ptrdiff_t((i * passes + pass) * latent));
            }
        }
        if (more) {
            get(g.acc, acc);
            get(g.g, g_now);
            get(g.logits, logits);
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const size_t slot = size_t(items[i].slot);
        for (int r = 0; r < 2; ++r) kv_->commit(kv_->kSelf, kv_->row(items[i].slot, r), 1);
        last_codes_[slot].assign(codes.begin() + std::ptrdiff_t(i * n_cb), codes.begin() + std::ptrdiff_t((i + 1) * n_cb));
    }
}

} // namespace vwedjat::nemotronlabs_voicechat_s2s_streaming
