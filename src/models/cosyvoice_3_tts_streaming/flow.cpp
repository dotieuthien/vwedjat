// Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
//               2025 Alibaba Inc (authors: Xiang Lyu, Bofan Zhou)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Flow matching: speech tokens -> mel frames (CausalMaskedDiffWithDiT, CausalConditionalCFM).
//
//   tokens -> embedding -> pre-lookahead convs -> token_mel_ratio copies of each = mu
//   x = fixed noise; n_timesteps Euler steps of dx/dt = DiT(x, cond, mu, spk, t), each with
//   classifier-free guidance: the DiT runs on a batch of 2, the second without mu, spk, cond.
//
// One graph holds every step. Activations are {C, T, batch} (channels innermost). Calls that
// are not the last start past the prompt's prefix, whose keys and values are cached per voice.

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::cosyvoice_3_tts_streaming {

namespace {

// Fixed by the DiT (F5-TTS blocks), not by an hparam
constexpr double  kPi = 3.14159265358979323846; // M_PI is not standard (MSVC)
constexpr int64_t kTimeFreqDim   = 256; // sinusoidal timestep embedding
constexpr float   kTimeScale     = 1000.0f;
constexpr int64_t kConvPosKernel = 31;  // conv_pos_embed
constexpr int64_t kConvPosGroups = 16;
constexpr int64_t kLookaheadConv2Kernel = 3;
constexpr float   kNormEps       = 1e-6f;
constexpr float   kRopeBase      = 10000.0f;

ggml_tensor * mish(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * softplus = ggml_log(ctx, ggml_scale_bias(ctx, ggml_exp(ctx, x), 1.0f, 1.0f));
    return ggml_mul(ctx, x, ggml_tanh(ctx, softplus));
}

// conv1d of x {C, T} with w {K, IC, OC}, zero padding: {OC, T'}
ggml_tensor * conv(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x, int left, int right) {
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x)); // {T, C}
    if (left || right) xt = ggml_pad_ext(ctx, xt, left, right, 0, 0, 0, 0, 0, 0);
    ggml_tensor * col = ggml_im2col(ctx, w, xt, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32); // {IC K, T'}
    ggml_tensor * y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]),
                                   ggml_reshape_2d(ctx, col, col->ne[0], col->ne[1]));
    return ggml_add(ctx, y, b);
}

// causal grouped conv1d of x {C, T, B}, w {K, C / G, C}: {C, T, B}
ggml_tensor * grouped_causal_conv(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x, int64_t groups) {
    const int64_t K = w->ne[0], cg = w->ne[1], C = x->ne[0], T = x->ne[1], B = x->ne[2];
    ggml_tensor * xt = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)); // {T, C, B}
    xt = ggml_pad_ext(ctx, xt, int(K - 1), 0, 0, 0, 0, 0, 0, 0);
    // im2col reads only the kernel's shape, which must show all C input channels
    ggml_tensor * col = ggml_im2col(ctx, ggml_reshape_3d(ctx, w, K, C, cg), xt, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32); // {C K, T, B}
    // a group's inputs are consecutive rows of the columns: {cg K, G, T, B} -> {cg K, T, G, B}
    col = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, col, cg * K, groups, T, B), 0, 2, 1, 3));
    ggml_tensor * y = ggml_mul_mat(ctx, ggml_reshape_3d(ctx, w, K * cg, C / groups, groups), col); // {C/G, T, G, B}
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));                                           // {C/G, G, T, B}
    return ggml_add(ctx, ggml_reshape_3d(ctx, y, C, T, B), b);
}

// LayerNorm without affine, then x * (1 + scale) + shift
ggml_tensor * modulate(ggml_context * ctx, ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, kNormEps), ggml_scale_bias(ctx, scale, 1.0f, 1.0f)), shift);
}

} // namespace

FlowWeights FlowWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t mel = p.n_mel, dim = p.dit_dim, inner = int64_t(p.dit_n_head) * p.dit_head_dim;
    const int64_t ff = dim * p.dit_ff_mult, la = p.pre_lookahead_channels;
    FlowWeights w;
    auto req = [&](const std::string & name, std::vector<int64_t> shape) { return ml.require("flow." + name, shape); };
    w.embed = req("input_embedding.weight", {mel, p.speech_vocab_size});
    w.la1_w = req("pre_lookahead_layer.conv1.weight", {p.pre_lookahead_len + 1, mel, la});
    w.la1_b = req("pre_lookahead_layer.conv1.bias", {la});
    w.la2_w = req("pre_lookahead_layer.conv2.weight", {kLookaheadConv2Kernel, la, mel});
    w.la2_b = req("pre_lookahead_layer.conv2.bias", {mel});
    w.spk_w = req("spk_embed_affine_layer.weight", {p.spk_embed_dim, mel});
    w.spk_b = req("spk_embed_affine_layer.bias", {mel});
    w.noise = ml.read_host("flow.noise", {mel, -1});

    const std::string e = "dit.";
    w.time1_w = req(e + "time_embed.time_mlp.0.weight", {kTimeFreqDim, dim});
    w.time1_b = req(e + "time_embed.time_mlp.0.bias", {dim});
    w.time2_w = req(e + "time_embed.time_mlp.2.weight", {dim, dim});
    w.time2_b = req(e + "time_embed.time_mlp.2.bias", {dim});
    w.in_w    = req(e + "input_embed.proj.weight", {4 * mel, dim}); // [x, cond, mu, spk]
    w.in_b    = req(e + "input_embed.proj.bias", {dim});
    w.pos1_w  = req(e + "input_embed.conv_pos_embed.conv1.0.weight", {kConvPosKernel, dim / kConvPosGroups, dim});
    w.pos1_b  = req(e + "input_embed.conv_pos_embed.conv1.0.bias", {dim});
    w.pos2_w  = req(e + "input_embed.conv_pos_embed.conv2.0.weight", {kConvPosKernel, dim / kConvPosGroups, dim});
    w.pos2_b  = req(e + "input_embed.conv_pos_embed.conv2.0.bias", {dim});
    for (uint32_t i = 0; i < p.dit_depth; ++i) {
        const std::string b = e + "transformer_blocks." + std::to_string(i) + ".";
        FlowBlock B;
        B.ada_w = req(b + "attn_norm.linear.weight", {dim, 6 * dim});
        B.ada_b = req(b + "attn_norm.linear.bias", {6 * dim});
        B.wq    = req(b + "attn.to_q.weight", {dim, inner});
        B.bq    = req(b + "attn.to_q.bias", {inner});
        B.wk    = req(b + "attn.to_k.weight", {dim, inner});
        B.bk    = req(b + "attn.to_k.bias", {inner});
        B.wv    = req(b + "attn.to_v.weight", {dim, inner});
        B.bv    = req(b + "attn.to_v.bias", {inner});
        B.wo    = req(b + "attn.to_out.0.weight", {inner, dim});
        B.bo    = req(b + "attn.to_out.0.bias", {dim});
        B.ff1_w = req(b + "ff.ff.0.0.weight", {dim, ff});
        B.ff1_b = req(b + "ff.ff.0.0.bias", {ff});
        B.ff2_w = req(b + "ff.ff.2.weight", {ff, dim});
        B.ff2_b = req(b + "ff.ff.2.bias", {dim});
        w.blocks.push_back(B);
    }
    w.out_ada_w = req(e + "norm_out.linear.weight", {dim, 2 * dim});
    w.out_ada_b = req(e + "norm_out.linear.bias", {2 * dim});
    w.out_w     = req(e + "proj_out.weight", {dim, mel});
    w.out_b     = req(e + "proj_out.bias", {mel});
    return w;
}

CosyVoice3FlowKVCachePool::CosyVoice3FlowKVCachePool(const Params & p, ggml_backend_dev_t device, int n_voices,
                                                     int64_t capacity)
    : KVCachePool("cosyvoice-3-tts-streaming flow", device, 2 * n_voices, /*padding_slots =*/ 0, [&] {
          KVGroupConfig attn;
          attn.name     = "prompt prefix";
          attn.history  = KVHistory::Static;
          attn.n_layers = int64_t(p.n_timesteps) * p.dit_depth;
          attn.n_heads  = p.dit_n_head;
          attn.head_dim = p.dit_head_dim;
          attn.capacity = capacity;
          attn.v_layout = KVLayout::PositionFirst; // as the product with the scores reads it
          KVGroupConfig conv;
          conv.name     = "conv_pos_embed context";
          conv.history  = KVHistory::Static;
          conv.n_layers = p.n_timesteps;
          conv.n_heads  = 1;
          conv.head_dim = p.dit_dim;
          conv.capacity = kConvPosKernel - 1;
          return std::vector<KVGroupConfig>{attn, conv};
      }()) {}

Flow::Flow(const Shared & s, GraphRunner & gr) : s_(s), gr_(gr) {
    if (!s.device) return;
    int64_t capacity = 0;
    for (const Speaker & spk : s.speakers) capacity = std::max(capacity, prefix_frames(spk));
    if (capacity == 0) return;
    kv_ = std::make_unique<CosyVoice3FlowKVCachePool>(s.p, s.device, int(s.speakers.size()), capacity);
    filled_.assign(s.speakers.size(), false);
}

int64_t Flow::prefix_frames(const Speaker & spk) const {
    const Params & p = s_.p;
    const int64_t chunk = int64_t(p.chunk_tokens) * p.token_mel_ratio;
    // a token's mu reads pre_lookahead_len tokens ahead; the convs over the frames read back only
    const int64_t own = (int64_t(spk.speech_tokens.size()) - int64_t(p.pre_lookahead_len)) * p.token_mel_ratio;
    return own > 0 ? own / chunk * chunk : 0;
}

std::vector<float> Flow::inference(const Speaker & spk, const std::vector<int32_t> & tokens, bool finalize) {
    metrics::Span span("flow");
    const ptrdiff_t voice = &spk - s_.speakers.data();
    const bool cached = kv_ && use_prefix_ && !finalize && voice >= 0 && size_t(voice) < s_.speakers.size() &&
                        prefix_frames(spk) > 0;
    if (!cached) return run(spk, -1, tokens, finalize, Pass::Whole);
    if (!filled_[size_t(voice)]) {
        run(spk, int(voice), {}, false, Pass::Fill);
        filled_[size_t(voice)] = true;
    }
    return run(spk, int(voice), tokens, false, Pass::Cached);
}

std::vector<float> Flow::run(const Speaker & spk, int voice, const std::vector<int32_t> & tokens, bool finalize,
                             Pass pass) {
    const Params &      p = s_.p;
    const FlowWeights & w = s_.flow;
    const int64_t mel = p.n_mel, dim = p.dit_dim, nh = p.dit_n_head, hd = p.dit_head_dim;
    const int64_t look = p.pre_lookahead_len, ratio = p.token_mel_ratio, depth = p.dit_depth;
    const int64_t n_ctx = kConvPosKernel - 1;

    std::vector<int32_t> all = spk.speech_tokens;
    all.insert(all.end(), tokens.begin(), tokens.end());
    for (int32_t id : all) {
        if (id < 0 || uint32_t(id) >= p.speech_vocab_size) {
            throw std::runtime_error("cosyvoice-3-tts-streaming: flow input token " + std::to_string(id) + ", expected < " +
                                     std::to_string(p.speech_vocab_size));
        }
    }
    const int64_t n_tok  = int64_t(all.size());
    const int64_t n_used = finalize ? n_tok : n_tok - look; // tokens that get mel frames
    const int64_t T1     = int64_t(spk.speech_tokens.size()) * ratio; // the prompt's frames
    const int64_t P      = pass == Pass::Whole ? 0 : prefix_frames(spk);
    // frames F0 .. T - 1 are computed: all, the prefix alone, or those past it
    const int64_t T  = pass == Pass::Fill ? P : n_used * ratio;
    const int64_t F0 = pass == Pass::Cached ? P : 0;
    const int64_t N  = T - F0, n_keys = T;
    if (pass != Pass::Fill && n_used <= int64_t(spk.speech_tokens.size())) return {};
    if (P > 0 && n_ctx > P) {
        throw std::logic_error("cosyvoice-3-tts-streaming: a prompt prefix of " + std::to_string(P) +
                               " frames, shorter than conv_pos_embed's context of " + std::to_string(n_ctx));
    }
    const int64_t n_noise = int64_t(w.noise.size()) / mel;
    if (T > n_noise) {
        throw std::runtime_error("cosyvoice-3-tts-streaming: flow over " + std::to_string(T) +
                                 " mel frames, flow.noise has " + std::to_string(n_noise));
    }
    CosyVoice3FlowKVCachePool * kv = pass == Pass::Whole ? nullptr : kv_.get();
    const std::vector<int> slots = {2 * voice, 2 * voice + 1};

    // graph nodes: ~60 per DiT block and step, and the cache's reads or writes
    const size_t max_nodes = 1024 + size_t(p.n_timesteps) * (96 + 72 * size_t(depth));
    ggml_context * ctx = gr_.begin(0, max_nodes);

    ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * emb   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, p.spk_embed_dim);
    ggml_tensor * cond  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mel, N); // the prompt's mel, then zeros
    ggml_tensor * x0    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mel, N);
    ggml_tensor * tfreq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kTimeFreqDim, p.n_timesteps);
    ggml_tensor * pos   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2 * N);
    ggml_tensor * mask  = finalize ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_keys, N);
    for (ggml_tensor * t : {ids, emb, cond, x0, tfreq, pos}) ggml_set_input(t);
    if (mask) ggml_set_input(mask);
    KVReadRows  attn_in, conv_in;
    KVWriteRows attn_out, conv_out;
    if (pass == Pass::Cached) {
        attn_in = kv->read_rows(ctx, CosyVoice3FlowKVCachePool::kAttention, 2, P);
        conv_in = kv->read_rows(ctx, CosyVoice3FlowKVCachePool::kConvPosition, 2, n_ctx);
    } else if (pass == Pass::Fill) {
        attn_out = kv->write_rows(ctx, CosyVoice3FlowKVCachePool::kAttention, 2, P);
        conv_out = kv->write_rows(ctx, CosyVoice3FlowKVCachePool::kConvPosition, 2, n_ctx);
    }
    std::vector<ggml_tensor *> writes;

    // mu: embedding, pre-lookahead convs (the lookahead tokens as right context, zeros at the end)
    ggml_tensor * h = ggml_get_rows(ctx, w.embed, ids); // {mel, n_tok}
    ggml_tensor * g = ggml_leaky_relu(ctx, conv(ctx, w.la1_w, w.la1_b, h, 0, finalize ? int(look) : 0), 0.01f, false);
    g = conv(ctx, w.la2_w, w.la2_b, g, int(kLookaheadConv2Kernel - 1), 0); // {mel, n_used}
    g = ggml_add(ctx, g, ggml_view_2d(ctx, h, mel, n_used, h->nb[1], 0));
    ggml_tensor * mu = ggml_reshape_2d(
        ctx, ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, g, mel, 1, n_used), mel, ratio, n_used, 1), mel, n_used * ratio);
    mu = ggml_view_2d(ctx, mu, mel, N, mu->nb[1], size_t(F0) * mu->nb[1]);

    // speaker: L2-normalized, projected
    ggml_tensor * e  = ggml_div(ctx, emb, ggml_sqrt(ctx, ggml_sum(ctx, ggml_sqr(ctx, emb))));
    ggml_tensor * sp = ggml_add(ctx, ggml_mul_mat(ctx, w.spk_w, e), w.spk_b); // {mel}
    sp = ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, sp, mel, 1), mel, N, 1, 1);

    // [cond, mu, spk] for the guided half of the batch, zeros for the other
    ggml_tensor * c = ggml_reshape_3d(ctx, ggml_concat(ctx, ggml_concat(ctx, cond, mu, 0), sp, 0), 3 * mel, N, 1);
    c = ggml_concat(ctx, c, ggml_scale(ctx, c, 0.0f), 2); // {3 mel, N, 2}

    // time embeddings of every step, and each block's modulation for every step
    ggml_tensor * temb = ggml_add(ctx, ggml_mul_mat(ctx, w.time1_w, tfreq), w.time1_b);
    temb = ggml_add(ctx, ggml_mul_mat(ctx, w.time2_w, ggml_silu(ctx, temb)), w.time2_b); // {dim, steps}
    ggml_tensor * st = ggml_silu(ctx, temb);
    std::vector<ggml_tensor *> ada;
    for (const FlowBlock & B : w.blocks) ada.push_back(ggml_add(ctx, ggml_mul_mat(ctx, B.ada_w, st), B.ada_b)); // {6 dim, steps}
    ggml_tensor * out_ada = ggml_add(ctx, ggml_mul_mat(ctx, w.out_ada_w, st), w.out_ada_b);                    // {2 dim, steps}

    // the cosine schedule and the Euler steps' t, in float as the reference computes them
    std::vector<float> ts(p.n_timesteps + 1);
    for (uint32_t i = 0; i <= p.n_timesteps; ++i) {
        ts[i] = 1.0f - std::cos(float(i) / float(p.n_timesteps) * 0.5f * float(kPi));
    }

    // conv_pos_embed's causal conv over the frames computed; in a cached pass after the
    // prefix's last frames into it, as a call over every frame has them. Fill stores those.
    const auto pos_conv = [&](ggml_tensor * wt, ggml_tensor * b, ggml_tensor * in, ggml_tensor * before) {
        if (!before) return mish(ctx, grouped_causal_conv(ctx, wt, b, in, kConvPosGroups));
        ggml_tensor * y = mish(ctx, grouped_causal_conv(ctx, wt, b, ggml_concat(ctx, before, in, 1), kConvPosGroups));
        return ggml_view_3d(ctx, y, dim, N, 2, y->nb[1], y->nb[2], size_t(n_ctx) * y->nb[1]);
    };
    const auto last_frames = [&](ggml_tensor * t) { // {dim, n_ctx, 2} before P
        return ggml_cont(ctx, ggml_view_3d(ctx, t, dim, n_ctx, 2, t->nb[1], t->nb[2], size_t(P - n_ctx) * t->nb[1]));
    };

    const float   scale = 1.0f / std::sqrt(float(hd));
    const int64_t half  = kTimeFreqDim / 2;
    std::vector<float> tf(size_t(kTimeFreqDim) * p.n_timesteps);
    ggml_tensor * x = x0;
    float t = ts[0], dt = ts[1] - ts[0];
    for (uint32_t step = 1; step <= p.n_timesteps; ++step) {
        // sinusoidal embedding of t (SinusPositionEmbedding)
        for (int64_t k = 0; k < half; ++k) {
            const float a = kTimeScale * t * std::exp(float(k) * -float(std::log(10000.0) / double(half - 1)));
            tf[size_t((step - 1) * kTimeFreqDim + k)]        = std::sin(a);
            tf[size_t((step - 1) * kTimeFreqDim + half + k)] = std::cos(a);
        }
        // part i of this step's column of a modulation
        auto part = [&](ggml_tensor * m, int64_t i) {
            return ggml_view_1d(ctx, m, dim, size_t(step - 1) * m->nb[1] + size_t(i * dim) * ggml_element_size(m));
        };

        ggml_tensor * xb = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, mel, N, 1), mel, N, 2, 1);
        ggml_tensor * a  = ggml_add(ctx, ggml_mul_mat(ctx, w.in_w, ggml_concat(ctx, xb, c, 0)), w.in_b); // {dim, N, 2}
        KVPair before;
        if (pass == Pass::Cached) {
            before = kv->read(ctx, conv_in, kv->state(CosyVoice3FlowKVCachePool::kConvPosition, int(step - 1)));
            before.k = ggml_reshape_3d(ctx, before.k, dim, n_ctx, 2);
            before.v = ggml_reshape_3d(ctx, before.v, dim, n_ctx, 2);
        }
        ggml_tensor * pe = pos_conv(w.pos1_w, w.pos1_b, a, before.k);
        if (pass == Pass::Fill) {
            const KVPair stored = kv->write(ctx, conv_out, int(step - 1), {last_frames(a), last_frames(pe)});
            writes.push_back(stored.k);
            writes.push_back(stored.v);
        }
        pe = pos_conv(w.pos2_w, w.pos2_b, pe, before.v);
        a = ggml_add(ctx, pe, a);

        for (size_t l = 0; l < w.blocks.size(); ++l) {
            const FlowBlock & B = w.blocks[l];
            const int layer = int((step - 1) * uint32_t(depth) + l);
            ggml_tensor * n = modulate(ctx, a, part(ada[l], 0), part(ada[l], 1));
            ggml_tensor * q = ggml_add(ctx, ggml_mul_mat(ctx, B.wq, n), B.bq);
            ggml_tensor * k = ggml_add(ctx, ggml_mul_mat(ctx, B.wk, n), B.bk);
            ggml_tensor * v = ggml_add(ctx, ggml_mul_mat(ctx, B.wv, n), B.bv);
            // rotary embedding over the first head_dim features of the unsplit projection
            // (x_transformers' partial rotary): only head 0 rotates
            q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, q, nh * hd, 1, 2 * N), pos, nullptr, int(hd),
                              GGML_ROPE_TYPE_NORMAL, 0, kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, k, nh * hd, 1, 2 * N), pos, nullptr, int(hd),
                              GGML_ROPE_TYPE_NORMAL, 0, kRopeBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            if (pass == Pass::Fill) {
                const KVPair stored = kv->write(ctx, attn_out, layer, {k, v});
                writes.push_back(stored.k);
                writes.push_back(stored.v);
            }
            ggml_tensor * Q  = ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd, nh, N, 2), 0, 2, 1, 3); // {hd, N, nh, 2}
            ggml_tensor * K  = ggml_permute(ctx, ggml_reshape_4d(ctx, k, hd, nh, N, 2), 0, 2, 1, 3);
            ggml_tensor * Vt = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v, hd, nh, N, 2), 1, 2, 0, 3)); // {N, hd, nh, 2}
            if (pass == Pass::Cached) {
                const KVPair prefix = kv->read(ctx, attn_in, kv->state(CosyVoice3FlowKVCachePool::kAttention, layer));
                K  = ggml_concat(ctx, prefix.k, ggml_cont(ctx, K), 1); // {hd, P + N, nh, 2}
                Vt = ggml_concat(ctx, prefix.v, Vt, 0);                // {P + N, hd, nh, 2}
            }
            ggml_tensor * kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, K, Q), mask, scale, 0.0f); // {keys, N, nh, 2}
            ggml_tensor * o  = ggml_mul_mat(ctx, Vt, kq);                                            // {hd, N, nh, 2}
            o = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), nh * hd, N, 2);
            o = ggml_add(ctx, ggml_mul_mat(ctx, B.wo, o), B.bo);
            a = ggml_add(ctx, a, ggml_mul(ctx, o, part(ada[l], 2)));

            n = modulate(ctx, a, part(ada[l], 3), part(ada[l], 4));
            n = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, B.ff1_w, n), B.ff1_b)); // tanh approximation
            n = ggml_add(ctx, ggml_mul_mat(ctx, B.ff2_w, n), B.ff2_b);
            a = ggml_add(ctx, a, ggml_mul(ctx, n, part(ada[l], 5)));
        }
        if (pass == Pass::Fill && step == p.n_timesteps) break; // the prefix's own velocity is not needed
        a = modulate(ctx, a, part(out_ada, 1), part(out_ada, 0)); // the final modulation is [scale, shift]
        ggml_tensor * vel = ggml_add(ctx, ggml_mul_mat(ctx, w.out_w, a), w.out_b); // {mel, N, 2}

        // guidance: (1 + cfg) v - cfg v_unconditioned
        ggml_tensor * v_c = ggml_view_2d(ctx, vel, mel, N, vel->nb[1], 0);
        ggml_tensor * v_u = ggml_view_2d(ctx, vel, mel, N, vel->nb[1], vel->nb[2]);
        ggml_tensor * d   = ggml_sub(ctx, ggml_scale(ctx, v_c, 1.0f + p.cfg_rate), ggml_scale(ctx, v_u, p.cfg_rate));
        x = ggml_add(ctx, x, ggml_scale(ctx, d, dt));
        t = t + dt;
        if (step < p.n_timesteps) dt = ts[step + 1] - t;
    }
    ggml_tensor * out = nullptr;
    if (pass == Pass::Fill) {
        out = writes.back();
    } else {
        out = ggml_cont(ctx, ggml_view_2d(ctx, x, mel, T - T1, x->nb[1], size_t(T1 - F0) * x->nb[1]));
        ggml_set_output(out);
    }
    ggml_cgraph * gf = gr_.graph(out);
    for (ggml_tensor * wr : writes) ggml_build_forward_expand(gf, wr);
    gr_.alloc(gf);

    std::vector<float> cnd(static_cast<size_t>(mel * N), 0.0f);
    if (T1 > F0) {
        std::copy(spk.mel.begin() + std::ptrdiff_t(mel * F0), spk.mel.begin() + std::ptrdiff_t(mel * std::min(T1, T)),
                  cnd.begin());
    }
    std::vector<int32_t> ps(static_cast<size_t>(2 * N));
    for (int64_t i = 0; i < 2 * N; ++i) ps[size_t(i)] = int32_t(F0 + i % N);
    ggml_backend_tensor_set(ids, all.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(emb, spk.embedding.data(), 0, ggml_nbytes(emb));
    ggml_backend_tensor_set(cond, cnd.data(), 0, ggml_nbytes(cond));
    ggml_backend_tensor_set(x0, w.noise.data() + mel * F0, 0, ggml_nbytes(x0));
    ggml_backend_tensor_set(tfreq, tf.data(), 0, ggml_nbytes(tfreq));
    ggml_backend_tensor_set(pos, ps.data(), 0, ggml_nbytes(pos));
    if (mask) {
        // chunk-causal: a frame sees every frame up to the end of its own chunk
        const int64_t chunk = int64_t(p.chunk_tokens) * ratio;
        std::vector<float> m(static_cast<size_t>(n_keys * N), 0.0f);
        for (int64_t i = 0; i < N; ++i) {
            for (int64_t j = ((F0 + i) / chunk + 1) * chunk; j < n_keys; ++j) m[size_t(i * n_keys + j)] = -INFINITY;
        }
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    }
    if (pass == Pass::Cached) {
        kv->set_rows(attn_in, slots);
        kv->set_rows(conv_in, slots);
    } else if (pass == Pass::Fill) {
        kv->reset(slots[0]);
        kv->reset(slots[1]);
        kv->set_rows(attn_out, slots);
        kv->set_rows(conv_out, slots);
    }
    gr_.compute(gf);
    if (pass == Pass::Fill) {
        for (int slot : slots) {
            kv->commit(CosyVoice3FlowKVCachePool::kAttention, slot, P);
            kv->commit(CosyVoice3FlowKVCachePool::kConvPosition, slot, n_ctx);
        }
        return {};
    }
    std::vector<float> res(static_cast<size_t>(mel * (T - T1)));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
