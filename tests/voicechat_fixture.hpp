#pragma once

// What the VoiceChat tests build without a checkpoint.

#include "layers/fastconformer.hpp"
#include "layers/nemo_features.hpp"
#include "models/nemotronlabs_voicechat_s2s_streaming/nemotronlabs_voicechat_s2s_streaming.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace voicechat_fixture {

// The front end of the published model.
inline vwedjat::layers::NemoFeaturesParams mel_params() {
    vwedjat::layers::NemoFeaturesParams p;
    p.sample_rate    = 16000;
    p.n_mels         = 128;
    p.n_fft          = 512;
    p.hop_length     = 160;
    p.win_length     = 400;
    p.preemph        = 0.97f;
    p.log_zero_guard = 1.0f / 16777216.0f;
    return p;
}

// torch.hann_window(n, periodic=False) in float arithmetic, as NemoFeatures computes its own.
inline std::vector<float> symmetric_hann(uint32_t n) {
    std::vector<float> window(n);
    for (uint32_t i = 0; i < n; ++i) window[i] = 0.5f * (1.0f - std::cos(2.0f * 3.14159265358979323846f * float(i) / float(n - 1)));
    return window;
}

// Weights no file holds: tensors of fixed-seed values on a device.
class RandomWeights {
public:
    RandomWeights(ggml_backend_dev_t device, uint32_t seed, size_t max_tensors = 512) : device_(device), rng_(seed) {
        const ggml_init_params params = {ggml_tensor_overhead() * max_tensors, nullptr, /*no_alloc =*/ true};
        ctx_ = ggml_init(params);
    }
    ~RandomWeights() {
        if (buf_) ggml_backend_buffer_free(buf_);
        ggml_free(ctx_);
    }
    RandomWeights(const RandomWeights &) = delete;
    RandomWeights & operator=(const RandomWeights &) = delete;

    // From now on every value is one that bfloat16 holds, whatever the tensor's type: what the
    // published file keeps in the float32 tensors of its LLM.
    void keep_bf16_values() { bf16_values_ = true; }

    // A tensor of these values; shape innermost first, F32, F16 or BF16.
    ggml_tensor * values(const std::vector<int64_t> & shape, std::vector<float> v, ggml_type type = GGML_TYPE_F32) {
        ggml_tensor * t = ggml_new_tensor(ctx_, type, int(shape.size()), shape.data());
        if (size_t(ggml_nelements(t)) != v.size()) throw std::logic_error("RandomWeights: a tensor's values do not fill its shape");
        if (bf16_values_) {
            std::vector<ggml_bf16_t> rounded(v.size());
            ggml_fp32_to_bf16_row(v.data(), rounded.data(), int64_t(v.size()));
            ggml_bf16_to_fp32_row(rounded.data(), v.data(), int64_t(v.size()));
        }
        pending_.emplace_back(t, std::move(v));
        return t;
    }
    // A tensor of values spread evenly over [mean - spread, mean + spread).
    ggml_tensor * uniform(const std::vector<int64_t> & shape, float spread, float mean = 0.0f, ggml_type type = GGML_TYPE_F32) {
        size_t n = 1;
        for (int64_t dim : shape) n *= size_t(dim);
        std::vector<float> v(n);
        // 24 bits of the generator: the same values on every platform
        for (float & x : v) x = mean + spread * (float(rng_() >> 8) / 8388608.0f - 1.0f);
        return values(shape, std::move(v), type);
    }
    // After the last tensor: puts them on the device.
    void allocate() {
        buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(device_));
        if (!buf_) throw std::runtime_error("RandomWeights: cannot allocate the tensors");
        for (const auto & [t, v] : pending_) {
            if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> half(v.size());
                ggml_fp32_to_fp16_row(v.data(), half.data(), int64_t(v.size()));
                ggml_backend_tensor_set(t, half.data(), 0, ggml_nbytes(t));
            } else if (t->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> brain(v.size());
                ggml_fp32_to_bf16_row(v.data(), brain.data(), int64_t(v.size()));
                ggml_backend_tensor_set(t, brain.data(), 0, ggml_nbytes(t));
            } else {
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            }
        }
        pending_.clear();
    }

private:
    ggml_backend_dev_t    device_;
    std::mt19937          rng_;
    ggml_context *        ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    bool                  bf16_values_ = false;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> pending_;
};

// An encoder with the streaming geometry of the published model (a frame a chunk, 17 mel
// frames read for it) and small everything else.
inline vwedjat::layers::FastConformerParams tiny_encoder_params() {
    vwedjat::layers::FastConformerParams p;
    p.n_mels        = 16;
    p.n_layer       = 1;
    p.n_embd        = 8;
    p.n_head        = 2;
    p.n_ff          = 16;
    p.conv_kernel   = 3;
    p.subsampling   = 8;
    p.sub_channels  = 4;
    p.pos_emb_max   = 8;
    p.left_context  = 4;
    p.right_context = 0;
    return p;
}

// Its weights. conv_type: the type of the convolutions' kernels, which a converter may store as halves.
inline vwedjat::layers::FastConformerWeights tiny_encoder(RandomWeights & rw, const vwedjat::layers::FastConformerParams & p,
                                                          ggml_type conv_type = GGML_TYPE_F32) {
    const int64_t d = p.n_embd, ff = p.n_ff, c = p.sub_channels, head_dim = d / p.n_head;
    vwedjat::layers::FastConformerWeights w;
    const std::vector<int64_t> kernels[5] = {{3, 3, 1, c}, {3, 3, 1, c}, {1, 1, c, c}, {3, 3, 1, c}, {1, 1, c, c}};
    for (int i = 0; i < 5; ++i) {
        w.sub_conv_w[i] = rw.uniform(kernels[i], 0.5f, 0.0f, conv_type);
        w.sub_conv_b[i] = rw.uniform({c}, 0.1f);
    }
    w.sub_out_w = rw.uniform({c * p.sub_bins(), d}, 0.3f);
    w.sub_out_b = rw.uniform({d}, 0.1f);
    w.pos_emb   = rw.values({d, 2 * int64_t(p.pos_emb_max) - 1}, vwedjat::layers::rel_pos_encoding(d, p.pos_emb_max));
    auto norm_w = [&] { return rw.uniform({d}, 0.1f, 1.0f); };
    auto norm_b = [&] { return rw.uniform({d}, 0.1f); };
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        vwedjat::layers::ConformerLayer L;
        L.ff1_norm_w  = norm_w();
        L.ff1_norm_b  = norm_b();
        L.ff1_up      = rw.uniform({d, ff}, 0.3f);
        L.ff1_down    = rw.uniform({ff, d}, 0.3f);
        L.att_norm_w  = norm_w();
        L.att_norm_b  = norm_b();
        L.q           = rw.uniform({d, d}, 0.3f);
        L.k           = rw.uniform({d, d}, 0.3f);
        L.v           = rw.uniform({d, d}, 0.3f);
        L.out         = rw.uniform({d, d}, 0.3f);
        L.pos         = rw.uniform({d, d}, 0.3f);
        L.pos_bias_u  = rw.uniform({head_dim, p.n_head}, 0.1f);
        L.pos_bias_v  = rw.uniform({head_dim, p.n_head}, 0.1f);
        L.conv_norm_w = norm_w();
        L.conv_norm_b = norm_b();
        L.pw1         = rw.uniform({d, 2 * d}, 0.3f);
        L.dw          = rw.uniform({p.conv_kernel, 1, d}, 0.5f, 0.0f, conv_type);
        L.dw_norm_w   = norm_w();
        L.dw_norm_b   = norm_b();
        L.pw2         = rw.uniform({d, d}, 0.3f);
        L.ff2_norm_w  = norm_w();
        L.ff2_norm_b  = norm_b();
        L.ff2_up      = rw.uniform({d, ff}, 0.3f);
        L.ff2_down    = rw.uniform({ff, d}, 0.3f);
        L.out_norm_w  = norm_w();
        L.out_norm_b  = norm_b();
        w.layers.push_back(L);
    }
    return w;
}

// An LLM with every kind of block and small everything: 4 Mamba heads of 8 in 2 groups with a
// state of 4, 4 query heads of 4 over 2 key / value heads, a vocabulary of 32.
struct TinyLlm {
    vwedjat::nemotronlabs_voicechat_s2s_streaming::Params     p;
    vwedjat::nemotronlabs_voicechat_s2s_streaming::LlmWeights w;
    ggml_tensor * proj_w = nullptr, * proj_b = nullptr; // encoder frame -> the LLM's embedding
};

// `matrices`: the type of the weights of a product and of the embedding table.
inline TinyLlm tiny_llm(RandomWeights & rw, const std::string & pattern = "M-*M-*", uint32_t vocab_size = 32,
                        ggml_type matrices = GGML_TYPE_F32) {
    namespace vc = vwedjat::nemotronlabs_voicechat_s2s_streaming;
    TinyLlm m;
    vc::Params & p = m.p;
    p.enc.n_embd    = 8;
    p.llm_embd      = 16;
    p.llm_layers    = uint32_t(pattern.size());
    p.llm_pattern   = pattern;
    p.llm_vocab     = vocab_size;
    p.mamba_heads   = 4;
    p.mamba_inner   = 32;
    p.mamba_conv    = 4;
    p.mamba_groups  = 2;
    p.mamba_xbc     = p.mamba_inner + 2 * p.mamba_groups * 4;
    p.llm_ff        = 24;
    p.attn_head_dim = 4;
    p.attn_q        = 16;
    p.attn_kv       = 8;
    p.llm_norm_eps  = 1e-5f;
    p.text_weight = 1.5f;
    p.audio_weight = 0.75f;
    p.func_weight = 2.0f;
    p.bos_id        = 1;
    p.eos_id        = 2;
    p.pad_id        = 3;

    const int64_t d = p.llm_embd, vocab = p.llm_vocab, heads = p.mamba_heads, inner = p.mamba_inner, xbc = p.mamba_xbc;
    auto norm = [&](int64_t n) { return rw.uniform({n}, 0.2f, 1.0f); };
    m.w.embed = rw.uniform({d, vocab}, 1.0f, 0.0f, matrices);
    for (const char kind : pattern) {
        vc::LlmLayer L;
        L.kind = kind;
        L.norm = norm(d);
        if (kind == 'M') {
            L.in_proj    = rw.uniform({d, inner + xbc + heads}, 0.4f, 0.0f, matrices);
            L.conv_w     = rw.uniform({p.mamba_conv, 1, xbc}, 0.5f);
            L.conv_b     = rw.uniform({xbc}, 0.2f);
            L.a_log      = rw.uniform({heads}, 0.7f);
            L.d          = rw.uniform({heads}, 0.3f, 1.0f);
            L.dt_bias    = rw.uniform({heads}, 1.0f);
            L.inner_norm = norm(inner);
            L.out_proj   = rw.uniform({inner, d}, 0.3f, 0.0f, matrices);
        } else if (kind == '-') {
            L.up   = rw.uniform({d, p.llm_ff}, 0.4f, 0.0f, matrices);
            L.down = rw.uniform({p.llm_ff, d}, 0.3f, 0.0f, matrices);
        } else if (kind == '*') {
            L.q = rw.uniform({d, p.attn_q}, 0.4f, 0.0f, matrices);
            L.k = rw.uniform({d, p.attn_kv}, 0.4f, 0.0f, matrices);
            L.v = rw.uniform({d, p.attn_kv}, 0.4f, 0.0f, matrices);
            L.o = rw.uniform({p.attn_q, d}, 0.4f, 0.0f, matrices);
        } else {
            throw std::logic_error("tiny_llm: a block of kind '" + std::string(1, kind) + "'");
        }
        m.w.layers.push_back(L);
    }
    m.w.norm_f        = norm(d);
    m.w.lm_head       = rw.uniform({d, vocab}, 0.5f, 0.0f, matrices);
    m.w.function_head = rw.uniform({d, vocab}, 0.5f, 0.0f, matrices);
    m.proj_w          = rw.uniform({int64_t(p.enc.n_embd), d}, 0.5f);
    m.proj_b          = rw.uniform({d}, 0.2f);
    return m;
}

// An RNN-T of six pieces and blank, with punctuation among them: what the decoder emits is
// not always what it shows.
struct TinyRnnt {
    vwedjat::nemotronlabs_voicechat_s2s_streaming::Params p;
    vwedjat::layers::RnntWeights                          w;
    std::vector<std::string>                              vocab;
};

inline TinyRnnt tiny_rnnt(RandomWeights & rw) {
    TinyRnnt m;
    m.vocab = {"\xE2\x96\x81" "a", "b", ".", ",", "\xE2\x96\x81" "c", "d"}; // the first and the fifth start a word
    m.p.enc.n_embd = 8;
    vwedjat::layers::RnntParams & r = m.p.rnnt;
    r.n_enc       = m.p.enc.n_embd;
    r.vocab_size  = uint32_t(m.vocab.size()) + 1;
    r.blank_id    = uint32_t(m.vocab.size());
    r.pred_embd   = 8;
    r.pred_hidden = 8;
    r.pred_layers = 1;
    r.joint_dim   = 8;
    r.max_symbols = 3;
    const int64_t h = r.pred_hidden, j = r.joint_dim, v = r.vocab_size;
    m.w.embed = rw.uniform({r.pred_embd, v}, 1.0f);
    m.w.lstm.push_back({rw.uniform({r.pred_embd, 4 * h}, 0.8f), rw.uniform({h, 4 * h}, 0.8f), rw.uniform({4 * h}, 0.3f),
                        rw.uniform({4 * h}, 0.3f)});
    m.w.joint_enc_w  = rw.uniform({r.n_enc, j}, 1.0f);
    m.w.joint_enc_b  = rw.uniform({j}, 0.3f);
    m.w.joint_pred_w = rw.uniform({h, j}, 1.0f);
    m.w.joint_pred_b = rw.uniform({j}, 0.3f);
    m.w.joint_out_w  = rw.uniform({j, v}, 1.0f);
    m.w.joint_out_b  = rw.uniform({v}, 0.3f);
    return m;
}

// A speech generator with small everything: 3 backbone blocks of 2 heads of 8, the last one with
// the long rotary base; a subword encoder of 2 heads of 4 over an alphabet of 5 characters; 3
// codebooks of 8 codes filled in 3 passes of one; a mixture of 4 components of rank 2; a voice of
// 3 positions. The vocabulary has tokens without a character of the alphabet and one with some.
struct TinyTts {
    vwedjat::nemotronlabs_voicechat_s2s_streaming::Params     p;
    vwedjat::nemotronlabs_voicechat_s2s_streaming::TtsWeights w;
    vwedjat::nemotronlabs_voicechat_s2s_streaming::TtsTables  tables;
};

// base: the sizes of the pieces made before it, which its own are added to.
// `backbone`: the type of the backbone's matrices.
inline TinyTts tiny_tts(RandomWeights & rw, uint32_t window = 64,
                        const vwedjat::nemotronlabs_voicechat_s2s_streaming::Params * base = nullptr,
                        ggml_type backbone = GGML_TYPE_F32) {
    namespace vc = vwedjat::nemotronlabs_voicechat_s2s_streaming;
    TinyTts m;
    if (base) m.p = *base;
    vc::Params & p = m.p;
    p.llm_vocab        = 12;
    p.bos_id           = 1;
    p.eos_id           = 2;
    p.pad_id           = 3;
    p.tts_embd         = 16;
    p.tts_layers       = 3;
    p.tts_heads        = 2;
    p.tts_head_dim     = 8;
    p.tts_ff           = 24;
    p.tts_window       = window;
    p.tts_global_every = 3;
    p.sub_embd         = 16;
    p.sub_heads        = 2;
    p.sub_head_dim     = 4;
    p.sub_ff           = 24;
    p.sub_chars        = 6;
    p.n_codebooks      = 3;
    p.codebook_size    = 8;
    p.latent           = 8;
    p.mog_layers       = 2;
    p.mog_predictions  = 4;
    p.mog_low_rank     = 2;
    p.mog_ff           = 24;
    p.mog_min_log_std  = -4.0f;
    p.mog_eps          = 1e-6f;
    p.guidance_scale   = 0.2f;
    p.top_p            = 0.95f;
    p.noise_scale      = 0.5f;
    p.exponent         = 1.0f; // 3 codebooks left, then 2, then 1: a pass each
    p.voice            = "tiny";
    p.voice_positions  = 3;

    const int64_t d = p.tts_embd, ff = p.tts_ff, att = int64_t(p.tts_heads) * p.tts_head_dim;
    const int64_t s = p.sub_embd, sff = p.sub_ff, satt = int64_t(p.sub_heads) * p.sub_head_dim;
    const int64_t latent = p.latent, k = p.mog_predictions, rank = p.mog_low_rank, mff = p.mog_ff;
    // a norm multiplies by 1 + weight
    auto norm = [&](int64_t n) { return rw.uniform({n}, 0.2f); };
    auto block = [&](int64_t width, int64_t inner, int64_t hidden, int64_t head_dim, ggml_type matrices = GGML_TYPE_F32) {
        vc::TtsLayer L;
        L.att_norm = norm(width);
        L.q        = rw.uniform({width, inner}, 0.4f, 0.0f, matrices);
        L.k        = rw.uniform({width, inner}, 0.4f, 0.0f, matrices);
        L.v        = rw.uniform({width, inner}, 0.4f, 0.0f, matrices);
        L.o        = rw.uniform({inner, width}, 0.4f, 0.0f, matrices);
        if (head_dim) {
            L.q_norm = norm(head_dim);
            L.k_norm = norm(head_dim);
        }
        L.post_att_norm = norm(width);
        L.ff_norm       = norm(width);
        L.gate          = rw.uniform({width, hidden}, 0.4f, 0.0f, matrices);
        L.up            = rw.uniform({width, hidden}, 0.4f, 0.0f, matrices);
        L.down          = rw.uniform({hidden, width}, 0.4f, 0.0f, matrices);
        L.post_ff_norm  = norm(width);
        return L;
    };
    vc::TtsWeights & w = m.w;
    for (uint32_t l = 0; l < p.tts_layers; ++l) w.layers.push_back(block(d, att, ff, p.tts_head_dim, backbone));
    w.norm        = norm(d);
    w.char_embed  = rw.uniform({s, p.sub_chars}, 1.0f);
    w.sub_layer   = block(s, satt, sff, 0);
    w.sub_norm    = norm(s);
    w.sub_proj    = rw.uniform({s, d}, 0.5f);
    w.special_emb = rw.uniform({s, 3}, 0.5f);
    w.cont_emb    = rw.uniform({s, 2}, 0.5f);
    w.fuse_audio_w = rw.uniform({d, d}, 0.5f);
    w.fuse_audio_b = rw.uniform({d}, 0.2f);
    w.fuse_text_w  = rw.uniform({d, d}, 0.5f);
    w.fuse_text_b  = rw.uniform({d}, 0.2f);
    w.fuse_gate    = rw.uniform({d}, 1.0f);
    w.fuse_scale   = rw.uniform({1}, 0.5f);
    w.fuse_norm    = norm(d);
    for (uint32_t i = 0; i < p.mog_layers; ++i) {
        vc::MogBlock B;
        B.pre_norm  = norm(d);
        B.gate      = rw.uniform({d, mff}, 0.4f);
        B.up        = rw.uniform({d, mff}, 0.4f);
        B.down      = rw.uniform({mff, d}, 0.4f);
        B.post_norm = norm(d);
        w.mog.push_back(B);
    }
    w.mog_norm    = norm(d);
    w.mog_logits  = rw.uniform({d, k}, 0.5f);
    w.mog_mus     = rw.uniform({d, k * rank}, 0.5f);
    w.mog_logs    = rw.uniform({d, 1}, 0.2f);
    w.mog_else    = rw.uniform({d, latent}, 0.3f);
    w.mog_low_mat = rw.uniform({rank, latent, k}, 0.7f);
    w.bos_emb     = rw.uniform({d}, 0.5f);
    w.null_emb    = rw.uniform({d}, 0.5f);
    w.embed_code  = rw.uniform({latent, d}, 0.5f);
    w.rvq_embs    = rw.uniform({latent, p.codebook_size, p.n_codebooks}, 1.0f);
    w.voice       = rw.uniform({d, p.voice_positions}, 1.0f);

    vc::TtsTables & t = m.tables;
    // ids 4 to 8 are the alphabet; 0 to 2 have none of its characters, 3 has "a" and "d" among others
    t.token_bytes     = {"<unk>", "<s>", "</s>", "<pad>", "a", "b", "c", "d", "e", "ab", "cab", "ad"};
    t.special_flags   = {0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0};
    t.bos_eos_pad     = 11;
    t.is_continuation = {0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0};
    t.subword_pad     = 12;
    t.silence_codes   = {2, 5, 1};
    t.eos_id          = p.eos_id;
    t.pad_id          = p.pad_id;
    t.code_pad        = int32_t(p.codebook_size);
    return m;
}

// A codec decoder whose three stages differ in rate and width.
struct TinyCodec {
    vwedjat::nemotronlabs_voicechat_s2s_streaming::Params       p;
    vwedjat::nemotronlabs_voicechat_s2s_streaming::CodecWeights w;
    std::vector<int64_t>                                        silence_codes, control_codes;
};

// base: the sizes of the pieces made before it, with their codebooks, which its own are added
// to; silence_codes are then a code of each of those.
inline TinyCodec tiny_codec(RandomWeights & rw, const vwedjat::nemotronlabs_voicechat_s2s_streaming::Params * base = nullptr,
                            std::vector<int64_t> silence_codes = {1, 3}) {
    namespace vc = vwedjat::nemotronlabs_voicechat_s2s_streaming;
    TinyCodec m;
    vc::Params & p = m.p;
    if (base) {
        p = *base;
    } else {
        p.n_codebooks   = 2;
        p.codebook_size = 4;
        p.latent        = 4;
    }
    p.codec_hidden  = 4;
    const uint32_t mult[3] = {1, 2, 3}, rates[3] = {2, 2, 3}; // the encoder's order: the decoder runs them from the last
    for (int i = 0; i < 3; ++i) {
        p.codec_mult[i]  = mult[i];
        p.codec_rates[i] = rates[i];
    }
    p.codec_kernel = 3;
    p.codec_blocks = 1;
    p.codec_n_fft  = 4;
    p.codec_hop    = 2;
    p.codec_samples_per_token = 2 * 2 * 3 * p.codec_hop;

    vc::CodecWeights & w = m.w;
    for (uint32_t c = 0; c < p.n_codebooks; ++c) {
        w.codebooks.push_back({rw.uniform({p.latent, p.codebook_size}, 1.0f), rw.values({1}, {1.0f})});
    }
    int64_t in = p.latent;
    for (int stage = 2; stage >= 0; --stage) {
        const int64_t c = int64_t(p.codec_hidden) * p.codec_mult[stage];
        vc::CodecStage S;
        S.up = rw.uniform({p.codec_rates[stage], c, in}, 0.6f);
        for (uint32_t b = 0; b < p.codec_blocks; ++b) {
            vc::CodecBlock B;
            B.dw_w   = rw.uniform({p.codec_kernel, 1, c}, 0.6f);
            B.dw_b   = rw.uniform({c}, 0.2f);
            B.norm_w = rw.uniform({c}, 0.3f, 1.0f);
            B.norm_b = rw.uniform({c}, 0.2f);
            B.pw1_w  = rw.uniform({c, 4 * c}, 0.5f);
            B.pw1_b  = rw.uniform({4 * c}, 0.2f);
            B.pw2_w  = rw.uniform({4 * c, c}, 0.5f);
            B.pw2_b  = rw.uniform({c}, 0.2f);
            S.blocks.push_back(B);
        }
        w.stages.push_back(std::move(S));
        in = c;
    }
    w.out = rw.uniform({in, int64_t(p.codec_n_fft) + 2}, 0.8f);
    m.silence_codes = std::move(silence_codes);
    for (int64_t i = 0; i < 3; ++i) m.control_codes.push_back(int64_t(p.codebook_size) + i);
    return m;
}

// The whole model, small: the pieces above with sizes that fit each other (16 mel bins, an
// encoder frame of 8 floats, 12 text tokens, 3 codebooks of 8 codes), without the RNNT. For the
// stages; `rw` is allocated by the caller after it, and outlives what runs on `s`.
inline void tiny_shared(RandomWeights & rw, ggml_backend_dev_t device, uint32_t max_positions,
                        vwedjat::nemotronlabs_voicechat_s2s_streaming::Shared & s) {
    const TinyLlm   llm   = tiny_llm(rw, "M-*M-*", 12);
    const TinyTts   tts   = tiny_tts(rw, 64, &llm.p);
    const TinyCodec codec = tiny_codec(rw, &tts.p, tts.tables.silence_codes);
    s.p               = codec.p;
    s.p.enc           = tiny_encoder_params();
    s.p.mel           = mel_params();
    s.p.mel.n_mels    = s.p.enc.n_mels;
    s.p.max_positions = max_positions;
    s.device          = device;
    s.enc             = tiny_encoder(rw, s.p.enc);
    s.proj_w          = llm.proj_w;
    s.proj_b          = llm.proj_b;
    s.llm             = llm.w;
    s.tts             = tts.w;
    s.tables          = tts.tables;
    s.codec           = codec.w;
    s.silence_codes   = codec.silence_codes;
    s.control_codes   = codec.control_codes;
    s.mel_window      = symmetric_hann(s.p.mel.win_length);
    // a filterbank of overlapping bands: any positive one makes frames the encoder can read
    const size_t n_bins = s.p.mel.n_fft / 2 + 1, n_mels = s.p.mel.n_mels, width = 2 * n_bins / (n_mels + 1);
    s.mel_fb.assign(n_mels * n_bins, 0.0f);
    for (size_t m = 0; m < n_mels; ++m) {
        for (size_t k = 0; k < width; ++k) s.mel_fb[m * n_bins + m * width / 2 + k] = 1.0f / float(width);
    }
}

} // namespace voicechat_fixture
