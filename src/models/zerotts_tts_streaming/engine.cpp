// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// The ZeroTTS backbone: a bidirectional text encoder, a causal global decoder over
// [voice | <soa> | frames] that cross-attends to the text, and a depth decoder that
// draws the channels of one frame (the control channel, then the codebooks) from the
// global hidden state.
//
// Layout:
//   - a Linear weight is {in, out}, as ggml_mul_mat takes it on its left;
//   - activations are (d_model, n_tokens); heads split as (d_head, n_heads, n_tokens);
//   - a K cache is position-major: element (dh, h, p) at p * d_model + h * d_head + dh.
//     A V cache is stored transposed, (n_ctx, d_model), so that the second product of
//     the attention reads it in place.
//
// A frame costs the reading of the weights, not the arithmetic: a matrix times the
// vectors of several requests takes the time of one. So the requests of a round go
// through every weight together. The depth decoder decodes their frames in one pass: its
// cache is only that frame's, a column per request. The global decoder steps them in one
// graph too; a request attends to its own caches there, at its own position.
//
// No attention mask anywhere: a slot holds one segment, the text has no padding, and the
// caches only hold positions already written, in causal order. The voice latents attend
// to each other in both directions and not to the text, which is what running them as
// one pass of their own, without cross-attention, computes.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vwedjat::zerotts_tts_streaming {
namespace {

// graph keys of the engine's GraphRunner; the depth decoder's graphs, one per depth and
// width, are from kLocalGraph on
enum : uint64_t { kTextGraph = 1, kVoiceGraph, kVoiceCopyGraph, kStepGraph, kLocalGraph };

const char * const kArch = "zerotts-tts-streaming";

// A copy into a cache is a root of the graph, added before the nodes that read the cache:
// ggml computes the nodes in the order they were added.
void add_root(GraphRunner & gr, ggml_cgraph *& gf, ggml_tensor * t) {
    if (!gf) gf = gr.graph(t);
    else     ggml_build_forward_expand(gf, t);
}

ggml_tensor * layer_norm(ggml_context * c, ggml_tensor * x, const Norm & n, float eps) {
    x = ggml_norm(c, x, eps);
    x = ggml_mul(c, x, n.w);
    return ggml_add(c, x, n.b);
}

// Linear, SiLU, Linear
ggml_tensor * feed_forward(ggml_context * c, ggml_tensor * x, const Ffn & f) {
    x = ggml_add(c, ggml_mul_mat(c, f.up_w, x), f.up_b);
    x = ggml_silu(c, x);
    return ggml_add(c, ggml_mul_mat(c, f.down_w, x), f.down_b);
}

// The model rotates adjacent pairs (c s c s ...): GGML_ROPE_TYPE_NORMAL. NEOX's halves
// would run and give worse audio.
ggml_tensor * rope(ggml_context * c, ggml_tensor * x, ggml_tensor * pos, int d_head, float theta) {
    return ggml_rope_ext(c, x, pos, nullptr, d_head, GGML_ROPE_TYPE_NORMAL, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

// (d_head, n_tok, n_heads) attention output -> (d_model, n_tok), through the output projection
ggml_tensor * merge_heads(ggml_context * c, const Attn & w, ggml_tensor * kqv, int d_model, int n_tok) {
    ggml_tensor * out = ggml_cont_2d(c, ggml_permute(c, kqv, 0, 2, 1, 3), d_model, n_tok);
    return ggml_mul_mat(c, w.o, out);
}

// Self-attention through a cache: writes the keys and values of `cur` (n_tok tokens) at
// position kv_head and attends over the first n_kv positions. `pos`: null for no RoPE.
ggml_tensor * attn_cached(GraphRunner & gr, ggml_context * c, ggml_cgraph *& gf, const Attn & w, ggml_tensor * cur, ggml_tensor * k_cache, ggml_tensor * v_cache,
                          ggml_tensor * pos, int n_tok, int kv_head, int n_kv, int n_heads, int d_model, int n_ctx,
                          float theta) {
    const int    d_head = d_model / n_heads;
    const size_t es     = sizeof(float);

    ggml_tensor * q = ggml_reshape_3d(c, ggml_mul_mat(c, w.q, cur), d_head, n_heads, n_tok);
    ggml_tensor * k = ggml_reshape_3d(c, ggml_mul_mat(c, w.k, cur), d_head, n_heads, n_tok);
    ggml_tensor * v = ggml_mul_mat(c, w.v, cur); // (d_model, n_tok)
    if (pos) {
        q = rope(c, q, pos, d_head, theta);
        k = rope(c, k, pos, d_head, theta);
    }

    ggml_tensor * k_dst = ggml_view_1d(c, k_cache, int64_t(n_tok) * d_model, es * d_model * kv_head);
    add_root(gr, gf, ggml_cpy(c, ggml_reshape_2d(c, k, d_model, n_tok), k_dst));
    ggml_tensor * v_dst = ggml_view_2d(c, v_cache, n_tok, d_model, es * n_ctx, es * kv_head);
    add_root(gr, gf, ggml_cpy(c, ggml_transpose(c, v), v_dst));

    ggml_tensor * k_all = ggml_view_3d(c, k_cache, d_head, n_kv, n_heads, es * d_model, es * d_head, 0);
    ggml_tensor * v_all = ggml_view_3d(c, v_cache, n_kv, d_head, n_heads, es * n_ctx, es * n_ctx * d_head, 0);

    ggml_tensor * qp = ggml_permute(c, q, 0, 2, 1, 3); // (dh, n_tok, H)
    ggml_tensor * kq = ggml_mul_mat(c, k_all, qp);     // (n_kv, n_tok, H)
    kq = ggml_soft_max_ext(c, kq, nullptr, 1.0f / std::sqrt(float(d_head)), 0.0f);
    return merge_heads(c, w, ggml_mul_mat(c, v_all, kq), d_model, n_tok);
}

// Self-attention of the depth decoder for `width` requests at once, each at depth `depth`
// of its own frame: one token a request. The caches hold n_depth positions a request,
// request after request, laid out as attn_cached()'s. No RoPE.
ggml_tensor * attn_local(GraphRunner & gr, ggml_context * c, ggml_cgraph *& gf, const Attn & w, ggml_tensor * cur, ggml_tensor * k_cache, ggml_tensor * v_cache, int depth,
                         int width, int n_heads, int d_model, int n_depth) {
    const int    d_head = d_model / n_heads, n_kv = depth + 1;
    const size_t es = sizeof(float), per_request = es * size_t(d_model) * size_t(n_depth);

    ggml_tensor * q = ggml_reshape_4d(c, ggml_mul_mat(c, w.q, cur), d_head, n_heads, 1, width);
    ggml_tensor * k = ggml_mul_mat(c, w.k, cur); // (d_model, width)
    ggml_tensor * v = ggml_mul_mat(c, w.v, cur);

    add_root(gr, gf, ggml_cpy(c, k, ggml_view_2d(c, k_cache, d_model, width, per_request, es * size_t(d_model) * size_t(depth))));
    add_root(gr, gf, ggml_cpy(c, ggml_reshape_3d(c, v, 1, d_model, width),
                    ggml_view_3d(c, v_cache, 1, d_model, width, es * size_t(n_depth), per_request, es * size_t(depth))));

    ggml_tensor * k_all = ggml_view_4d(c, k_cache, d_head, n_kv, n_heads, width, es * size_t(d_model), es * size_t(d_head), per_request, 0);
    ggml_tensor * v_all = ggml_view_4d(c, v_cache, n_kv, d_head, n_heads, width, es * size_t(n_depth),
                                       es * size_t(n_depth) * size_t(d_head), per_request, 0);

    ggml_tensor * qp = ggml_permute(c, q, 0, 2, 1, 3); // (dh, 1, H, width)
    ggml_tensor * kq = ggml_mul_mat(c, k_all, qp);     // (n_kv, 1, H, width)
    kq = ggml_soft_max_ext(c, kq, nullptr, 1.0f / std::sqrt(float(d_head)), 0.0f);
    ggml_tensor * out = ggml_cont_2d(c, ggml_mul_mat(c, v_all, kq), d_model, width); // (dh, 1, H, width): the heads in order
    return ggml_mul_mat(c, w.o, out);
}

void set_i32(ggml_tensor * t, const std::vector<int32_t> & v) {
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(int32_t));
}

std::vector<int32_t> iota(int n) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    std::iota(v.begin(), v.end(), 0);
    return v;
}

// Top-k, then nucleus, then the CDF against `u`. The same seed gives the same codes as
// the reference only if every step here is the reference's: the order of ties, the rank
// that crosses top-p, the clamps.
int32_t sample(const float * logits, int n, float u, float temperature, int topk, float topp, std::vector<int> & order,
               std::vector<float> & p) {
    const float t = std::max(temperature, 1e-4f);
    const int   k = std::max(1, std::min(topk, n));

    // ties go to the lower index, as a stable descending sort
    order.resize(size_t(n));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });

    p.assign(size_t(k), 0.0f);
    const float top = logits[order[0]] / t;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        p[size_t(i)] = std::exp(logits[order[size_t(i)]] / t - top);
        sum += p[size_t(i)];
    }
    for (int i = 0; i < k; ++i) p[size_t(i)] /= sum;

    // a rank is dropped once the mass before it covers top-p: the one that crosses it stays
    const float pp = std::min(std::max(topp, 1e-6f), 1.0f);
    float cum = 0.0f, kept = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float pi = p[size_t(i)];
        if (cum <= pp) kept += pi;
        else p[size_t(i)] = 0.0f;
        cum += pi;
    }
    if (kept <= 0.0f) {
        p[0] = 1.0f;
        kept = 1.0f;
    }

    const float uu = std::min(std::max(u, 0.0f), 0.999999f);
    float cdf = 0.0f;
    for (int i = 0; i < k; ++i) {
        cdf += p[size_t(i)] / kept;
        if (cdf > uu) return int32_t(order[size_t(i)]);
    }
    return int32_t(order[0]);
}

void repetition_penalty(float * logits, int n, const uint8_t * seen, float penalty) {
    if (penalty == 1.0f) return;
    for (int i = 0; i < n; ++i) {
        if (seen[i]) logits[i] = logits[i] < 0.0f ? logits[i] * penalty : logits[i] / penalty;
    }
}

} // namespace

//
// weights
//

EngineWeights EngineWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t d = p.d_model;
    auto norm = [&](const std::string & name) { return Norm{ml.require(name + ".weight", {d}), ml.require(name + ".bias", {d})}; };
    auto attn = [&](const std::string & prefix) {
        return Attn{ml.require(prefix + "_q.weight", {d, d}), ml.require(prefix + "_k.weight", {d, d}),
                    ml.require(prefix + "_v.weight", {d, d}), ml.require(prefix + "_o.weight", {d, d})};
    };
    auto ffn = [&](const std::string & layer, int64_t ff) {
        return Ffn{ml.require(layer + ".ffn_up.weight", {d, ff}), ml.require(layer + ".ffn_up.bias", {ff}),
                   ml.require(layer + ".ffn_down.weight", {ff, d}), ml.require(layer + ".ffn_down.bias", {d})};
    };

    EngineWeights w;
    w.text_embed  = ml.require("text_embed.weight", {d, p.vocab_size});
    w.text_ln_f   = norm("text_ln_f");
    w.ln_f        = norm("ln_f");
    w.depth_embed = ml.require("local.depth_embed", {d, p.n_depth});
    w.local_ln_f  = norm("local.ln_f");
    ml.ignore_prefix("text_mask_embed"); // training only: the embedding of a masked text token

    for (uint32_t i = 0; i < p.n_layers; ++i) {
        const std::string t = "txt." + std::to_string(i);
        TextLayer txt;
        txt.norm_attn = norm(t + ".norm_attn");
        txt.attn      = attn(t + ".attn");
        txt.norm_ffn  = norm(t + ".norm_ffn");
        txt.ffn       = ffn(t, p.d_ff);
        w.txt.push_back(txt);

        const std::string s = "dec." + std::to_string(i);
        DecLayer dec;
        dec.norm_self    = norm(s + ".norm_self");
        dec.self         = attn(s + ".self");
        dec.norm_cross   = norm(s + ".norm_cross");
        dec.norm_context = norm(s + ".norm_context");
        dec.cross        = attn(s + ".cross");
        dec.norm_ffn     = norm(s + ".norm_ffn");
        dec.ffn          = ffn(s, p.d_ff);
        w.dec.push_back(dec);
    }
    for (uint32_t i = 0; i < p.local_n_layers; ++i) {
        const std::string l = "loc." + std::to_string(i);
        LocalLayer loc;
        loc.norm_attn = norm(l + ".norm_attn");
        loc.attn      = attn(l + ".attn");
        loc.norm_ffn  = norm(l + ".norm_ffn");
        loc.ffn       = ffn(l, p.local_d_ff);
        w.loc.push_back(loc);
    }
    for (uint32_t k = 0; k < p.num_codebooks; ++k) {
        // one row more than the codes: the padding code of training, never fed here
        w.audio_embed.push_back(ml.require("audio_embed." + std::to_string(k) + ".weight", {d, p.codebook_size + 1}));
        w.audio_head.push_back(ml.require("audio_head." + std::to_string(k) + ".weight", {d, p.codebook_size}));
    }
    return w;
}

//
// engine
//

Engine::Engine(const Shared & s, GraphRunner & gr, int max_slots, int max_batch)
    : s_(s), gr_(gr), slots_(size_t(max_slots)), voices_(s.voices.size()) {
    const Params & p = s_.p;
    if (max_batch < 1) throw std::logic_error(std::string(kArch) + ": batches of " + std::to_string(max_batch) + " requests");
    // a round of n requests runs at the first of these widths that holds them: a graph per
    // depth and width stays built, and a column more costs next to nothing
    for (int w = 1; w < max_batch; w *= 2) widths_.push_back(w);
    widths_.push_back(max_batch);
    ggml_init_params params = {ggml_tensor_overhead() * 2 * p.local_n_layers, nullptr, /*no_alloc =*/ true};
    local_ctx_ = ggml_init(params);
    for (uint32_t i = 0; i < p.local_n_layers; ++i) {
        lkv_k_.push_back(ggml_new_tensor_1d(local_ctx_, GGML_TYPE_F32, int64_t(p.d_model) * p.n_depth * max_batch));
        lkv_v_.push_back(ggml_new_tensor_1d(local_ctx_, GGML_TYPE_F32, int64_t(p.d_model) * p.n_depth * max_batch));
    }
    local_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(local_ctx_, ggml_backend_dev_buffer_type(gr_.device()));
    if (!local_buf_) {
        ggml_free(local_ctx_);
        throw std::runtime_error(std::string(kArch) + ": cannot allocate the depth decoder's cache on " +
                                 ggml_backend_dev_name(gr_.device()));
    }
    local_.resize(size_t(p.n_depth) * widths_.size());
    logits_.resize(std::max<size_t>(p.codebook_size, 2) * size_t(max_batch));
}

Engine::~Engine() {
    for (Slot & st : slots_) {
        if (st.buf) ggml_backend_buffer_free(st.buf);
        if (st.ctx) ggml_free(st.ctx);
    }
    for (VoiceCache & voice : voices_) {
        if (voice.buf) ggml_backend_buffer_free(voice.buf);
        if (voice.ctx) ggml_free(voice.ctx);
    }
    ggml_backend_buffer_free(local_buf_);
    ggml_free(local_ctx_);
}

size_t Engine::slot_bytes(const Params & p) {
    // per layer: the decoder's keys and values, and the text's
    return size_t(p.n_layers) * 2 * p.d_model * (size_t(p.n_ctx()) + p.max_text) * sizeof(float);
}

// A slot's caches are some 50 MB at the default sizes, so a slot that never runs has none.
Engine::Slot & Engine::slot_state(int slot) {
    if (slot < 0 || size_t(slot) >= slots_.size()) {
        throw std::logic_error(std::string(kArch) + ": slot " + std::to_string(slot) + " of " + std::to_string(slots_.size()));
    }
    Slot & st = slots_[size_t(slot)];
    if (st.ctx) return st;

    const Params & p = s_.p;
    ggml_init_params params = {ggml_tensor_overhead() * 4 * p.n_layers, nullptr, /*no_alloc =*/ true};
    st.ctx = ggml_init(params);
    for (uint32_t i = 0; i < p.n_layers; ++i) {
        st.kv_k.push_back(ggml_new_tensor_1d(st.ctx, GGML_TYPE_F32, int64_t(p.d_model) * p.n_ctx()));
        st.kv_v.push_back(ggml_new_tensor_1d(st.ctx, GGML_TYPE_F32, int64_t(p.d_model) * p.n_ctx()));
        st.cx_k.push_back(ggml_new_tensor_1d(st.ctx, GGML_TYPE_F32, int64_t(p.d_model) * p.max_text));
        st.cx_v.push_back(ggml_new_tensor_1d(st.ctx, GGML_TYPE_F32, int64_t(p.d_model) * p.max_text));
    }
    st.buf = ggml_backend_alloc_ctx_tensors_from_buft(st.ctx, ggml_backend_dev_buffer_type(gr_.device()));
    if (!st.buf) {
        ggml_free(st.ctx);
        st = Slot{};
        throw std::runtime_error(std::string(kArch) + ": cannot allocate the caches of slot " + std::to_string(slot) + " on " +
                                 ggml_backend_dev_name(gr_.device()));
    }
    st.h.assign(p.d_model, 0.0f);
    st.seen.assign(size_t(p.num_codebooks) * p.codebook_size, 0);
    return st;
}

int Engine::n_frames(int slot) const {
    const Slot & st = slots_.at(size_t(slot));
    return std::max(0, st.n_kv - int(s_.p.n_voice_queries) - 1);
}

const std::vector<float> & Engine::hidden(int slot) const {
    return slots_.at(size_t(slot)).h;
}

void Engine::begin(int slot, const std::vector<int32_t> & text_ids, const float * voice) {
    begin(std::vector<Segment>{{slot, &text_ids, voice}});
}

void Engine::begin(const std::vector<Segment> & segments) {
    const Params & p = s_.p;
    for (size_t i = 0; i < segments.size(); ++i) {
        const std::vector<int32_t> & text_ids = *segments[i].text_ids;
        if (text_ids.empty() || text_ids.size() > p.max_text) {
            throw std::runtime_error(std::string(kArch) + ": a segment of " + std::to_string(text_ids.size()) +
                                     " text tokens, not 1 to " + std::to_string(p.max_text));
        }
        for (int32_t id : text_ids) {
            if (id < 0 || uint32_t(id) >= p.vocab_size) {
                throw std::runtime_error(std::string(kArch) + ": text token " + std::to_string(id) + " outside the vocabulary of " +
                                         std::to_string(p.vocab_size));
            }
        }
        for (size_t other = 0; other < i; ++other) {
            if (segments[other].slot == segments[i].slot) {
                throw std::logic_error(std::string(kArch) + ": slot " + std::to_string(segments[i].slot) + " twice in a begin()");
            }
        }
        const int preset = segments[i].preset;
        if (preset >= 0 ? size_t(preset) >= voices_.size() || segments[i].voice : !segments[i].voice) {
            throw std::logic_error(std::string(kArch) + ": a segment takes latents or one of the checkpoint's " +
                                   std::to_string(voices_.size()) + " voices (preset " + std::to_string(preset) + ")");
        }
    }
    // a graph holds so many nodes: a segment's attention is some 20 of them a layer of the text encoder
    const size_t most = 32;
    for (size_t first = 0; first < segments.size(); first += most) {
        const size_t last = std::min(segments.size(), first + most);
        std::vector<Slot *> slots;
        std::vector<const std::vector<int32_t> *> ids;
        for (size_t i = first; i < last; ++i) {
            Slot & st = slot_state(segments[i].slot);
            st.n_kv = 0;
            std::fill(st.seen.begin(), st.seen.end(), uint8_t(0));
            slots.push_back(&st);
            ids.push_back(segments[i].text_ids);
        }
        run_text(slots, ids);
        // The voices: latents are run; a voice of the checkpoint is run the first time and
        // kept, and copied into the slots that take it after.
        std::vector<Slot *> copy_to;
        std::vector<int>    copy_of;
        for (size_t i = first; i < last; ++i) {
            Slot & st = *slots[i - first];
            const int preset = segments[i].preset;
            if (preset < 0) {
                run_voice(st, segments[i].voice);
            } else if (!voices_[size_t(preset)].ctx) {
                run_voice(st, s_.voices[size_t(preset)].latents.data());
                copy_voices({&st}, {preset}, /*save =*/ true);
            } else {
                copy_to.push_back(&st);
                copy_of.push_back(preset);
            }
        }
        if (!copy_to.empty()) copy_voices(copy_to, copy_of, /*save =*/ false);
        // <soa>: the first position that sees the text; its hidden state predicts frame 0
        run_steps(slots, std::vector<const int32_t *>(slots.size(), nullptr));
    }
}

// The text encoder, then the text projected once into every decoder layer's
// cross-attention keys and values: they do not change within a segment. The tokens of the
// segments follow each other: the products with the weights take them all at once, and a
// segment attends to its own tokens.
void Engine::run_text(const std::vector<Slot *> & slots, const std::vector<const std::vector<int32_t> *> & ids) {
    metrics::Span span("text_encoder");
    const Params & p = s_.p;
    const EngineWeights & w = s_.engine;
    const int    d_model = int(p.d_model), n_heads = int(p.n_heads), d_head = d_model / n_heads;
    const size_t es      = sizeof(float);
    int n_all = 0; // tokens of every segment
    for (const std::vector<int32_t> * text : ids) n_all += int(text->size());

    ggml_context * c  = gr_.begin(kTextGraph);
    ggml_cgraph *  gf = nullptr;
    ggml_tensor * in_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_all);
    ggml_tensor * in_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_all); // a token's place in its own segment
    ggml_set_input(in_ids);
    ggml_set_input(in_pos);

    // `n` tokens from token `at` of a (d_head, n_heads, tokens) tensor
    auto tokens = [&](ggml_tensor * t, int at, int n) {
        return ggml_view_3d(c, t, d_head, n_heads, n, t->nb[1], t->nb[2], size_t(at) * t->nb[2]);
    };
    const float scale = 1.0f / std::sqrt(float(d_head));

    ggml_tensor * x = ggml_get_rows(c, w.text_embed, in_ids); // (d, tokens)
    for (const TextLayer & l : w.txt) {
        ggml_tensor * a = layer_norm(c, x, l.norm_attn, p.layer_norm_eps);
        ggml_tensor * q = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, l.attn.q, a), d_head, n_heads, n_all), in_pos, d_head, p.rope_theta);
        ggml_tensor * k = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, l.attn.k, a), d_head, n_heads, n_all), in_pos, d_head, p.rope_theta);
        ggml_tensor * v = ggml_reshape_3d(c, ggml_mul_mat(c, l.attn.v, a), d_head, n_heads, n_all);
        ggml_tensor * all = nullptr; // (d_model, tokens), segment after segment
        int at = 0;
        for (const std::vector<int32_t> * text : ids) {
            const int n = int(text->size());
            ggml_tensor * qp = ggml_permute(c, tokens(q, at, n), 0, 2, 1, 3); // (dh, n, H)
            ggml_tensor * kp = ggml_permute(c, tokens(k, at, n), 0, 2, 1, 3);
            ggml_tensor * kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), nullptr, scale, 0.0f); // (n, n, H)
            ggml_tensor * vt = ggml_cont(c, ggml_permute(c, tokens(v, at, n), 1, 2, 0, 3));         // (n, dh, H)
            ggml_tensor * own = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, vt, kq), 0, 2, 1, 3), d_model, n);
            all = all ? ggml_concat(c, all, own, 1) : own;
            at += n;
        }
        x = ggml_add(c, x, ggml_mul_mat(c, l.attn.o, all));
        ggml_tensor * f = layer_norm(c, x, l.norm_ffn, p.layer_norm_eps);
        x = ggml_add(c, x, feed_forward(c, f, l.ffn));
    }
    ggml_tensor * states = layer_norm(c, x, w.text_ln_f, p.layer_norm_eps);

    for (size_t i = 0; i < w.dec.size(); ++i) {
        const DecLayer & l = w.dec[i];
        ggml_tensor * ctx = layer_norm(c, states, l.norm_context, p.layer_norm_eps);
        ggml_tensor * k   = ggml_reshape_3d(c, ggml_mul_mat(c, l.cross.k, ctx), d_head, n_heads, n_all);
        if (p.cross_qk_norm) k = ggml_rms_norm(c, k, p.qk_norm_eps);
        k = ggml_reshape_2d(c, rope(c, k, in_pos, d_head, p.rope_theta), d_model, n_all);
        ggml_tensor * v = ggml_mul_mat(c, l.cross.v, ctx); // (d, tokens)

        int at = 0;
        for (size_t b = 0; b < slots.size(); ++b) {
            const int n = int(ids[b]->size());
            ggml_tensor * k_own = ggml_view_2d(c, k, d_model, n, k->nb[1], size_t(at) * k->nb[1]);
            ggml_tensor * v_own = ggml_view_2d(c, v, d_model, n, v->nb[1], size_t(at) * v->nb[1]);
            add_root(gr_, gf, ggml_cpy(c, k_own, ggml_view_2d(c, slots[b]->cx_k[i], d_model, n, es * size_t(d_model), 0)));
            add_root(gr_, gf, ggml_cpy(c, ggml_transpose(c, v_own), ggml_view_2d(c, slots[b]->cx_v[i], n, d_model, es * p.max_text, 0)));
            at += n;
        }
    }

    gr_.alloc(gf);
    std::vector<int32_t> all_ids, positions;
    for (const std::vector<int32_t> * text : ids) {
        all_ids.insert(all_ids.end(), text->begin(), text->end());
        for (size_t i = 0; i < text->size(); ++i) positions.push_back(int32_t(i));
    }
    set_i32(in_ids, all_ids);
    set_i32(in_pos, positions);
    gr_.compute(gf);
    for (size_t b = 0; b < slots.size(); ++b) slots[b]->n_text = int(ids[b]->size());
}

void Engine::run_voice(Slot & st, const float * voice) {
    metrics::Span span("voice_prefix");
    const Params & p = s_.p;
    const EngineWeights & w = s_.engine;
    const int V = int(p.n_voice_queries), d_model = int(p.d_model);

    ggml_context * c  = gr_.begin(kVoiceGraph);
    ggml_cgraph *  gf = nullptr;
    ggml_tensor * in_x   = ggml_new_tensor_2d(c, GGML_TYPE_F32, d_model, V);
    ggml_tensor * in_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, V);
    ggml_set_input(in_x);
    ggml_set_input(in_pos);

    ggml_tensor * x = in_x;
    for (size_t i = 0; i < w.dec.size(); ++i) {
        const DecLayer & l = w.dec[i];
        ggml_tensor * a = layer_norm(c, x, l.norm_self, p.layer_norm_eps);
        x = ggml_add(c, x, attn_cached(gr_, c, gf, l.self, a, st.kv_k[i], st.kv_v[i], in_pos, V, /*kv_head =*/ 0, /*n_kv =*/ V,
                                       int(p.n_heads), d_model, int(p.n_ctx()), p.rope_theta));
        ggml_tensor * f = layer_norm(c, x, l.norm_ffn, p.layer_norm_eps);
        x = ggml_add(c, x, feed_forward(c, f, l.ffn));
    }
    add_root(gr_, gf, x);

    gr_.alloc(gf);
    ggml_backend_tensor_set(in_x, voice, 0, size_t(d_model) * size_t(V) * sizeof(float));
    set_i32(in_pos, iota(V));
    gr_.compute(gf);
    st.n_kv = V;
}

// The keys and values of the voice's positions are the first n_voice_queries of a layer's
// caches: the keys position-major, the values transposed, as attn_cached() leaves them.
void Engine::copy_voices(const std::vector<Slot *> & slots, const std::vector<int> & presets, bool save) {
    const Params & p = s_.p;
    const int64_t V = p.n_voice_queries, d_model = p.d_model;
    const size_t  es = sizeof(float);
    for (int preset : presets) {
        VoiceCache & voice = voices_[size_t(preset)];
        if (voice.ctx) continue;
        ggml_init_params params = {ggml_tensor_overhead() * 2 * p.n_layers, nullptr, /*no_alloc =*/ true};
        voice.ctx = ggml_init(params);
        for (uint32_t l = 0; l < p.n_layers; ++l) {
            voice.k.push_back(ggml_new_tensor_1d(voice.ctx, GGML_TYPE_F32, d_model * V));
            voice.v.push_back(ggml_new_tensor_1d(voice.ctx, GGML_TYPE_F32, d_model * V));
        }
        voice.buf = ggml_backend_alloc_ctx_tensors_from_buft(voice.ctx, ggml_backend_dev_buffer_type(gr_.device()));
        if (!voice.buf) {
            ggml_free(voice.ctx);
            voice = VoiceCache{};
            throw std::runtime_error(std::string(kArch) + ": cannot allocate the caches of voice '" + s_.voices[size_t(preset)].name +
                                     "' on " + ggml_backend_dev_name(gr_.device()));
        }
    }

    ggml_context * c  = gr_.begin(kVoiceCopyGraph);
    ggml_cgraph *  gf = nullptr;
    for (size_t i = 0; i < slots.size(); ++i) {
        const VoiceCache & voice = voices_[size_t(presets[i])];
        for (uint32_t l = 0; l < p.n_layers; ++l) {
            ggml_tensor * k_slot  = ggml_view_1d(c, slots[i]->kv_k[l], d_model * V, 0);
            ggml_tensor * v_slot  = ggml_view_2d(c, slots[i]->kv_v[l], V, d_model, es * size_t(p.n_ctx()), 0);
            ggml_tensor * v_voice = ggml_view_2d(c, voice.v[l], V, d_model, es * size_t(V), 0);
            add_root(gr_, gf, save ? ggml_cpy(c, k_slot, voice.k[l]) : ggml_cpy(c, voice.k[l], k_slot));
            add_root(gr_, gf, save ? ggml_cpy(c, v_slot, v_voice) : ggml_cpy(c, v_voice, v_slot));
        }
    }
    gr_.alloc(gf);
    gr_.compute(gf);
    if (!save) {
        for (Slot * st : slots) st->n_kv = int(V);
    }
}

// One decoder position of each of `slots`, at the slot's n_kv: <soa> when the `codes` are
// null, else a frame as <slot> plus the sum of its codebook embeddings. The products with
// the weights take all the slots at once; the attention of a slot is its own, over its
// caches up to its position and over its text.
void Engine::run_steps(const std::vector<Slot *> & slots, const std::vector<const int32_t *> & codes) {
    metrics::Span span("decoder_step");
    const Params & p = s_.p;
    const EngineWeights & w = s_.engine;
    const int    d_model = int(p.d_model), n_heads = int(p.n_heads), d_head = d_model / n_heads, K = int(p.num_codebooks);
    const int    n = int(slots.size()), n_ctx = int(p.n_ctx());
    const size_t es = sizeof(float);

    ggml_context * c  = gr_.begin(kStepGraph);
    ggml_cgraph *  gf = nullptr;
    ggml_tensor * in_ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, n, 1 + K); // the control token, then a code per codebook
    ggml_tensor * in_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    ggml_set_input(in_ids);
    ggml_set_input(in_pos);

    // all the slots feed a frame back, or all are at their <soa>
    const bool frames = codes[0] != nullptr;
    for (const int32_t * frame : codes) {
        if ((frame != nullptr) != frames) throw std::logic_error(std::string(kArch) + ": frames and <soa> in one step");
    }
    ggml_tensor * x = ggml_get_rows(c, w.text_embed, ggml_view_1d(c, in_ids, n, 0)); // (d, n)
    for (int k = 0; frames && k < K; ++k) {
        ggml_tensor * ids = ggml_view_1d(c, in_ids, n, size_t(1 + k) * size_t(n) * sizeof(int32_t));
        x = ggml_add(c, x, ggml_get_rows(c, w.audio_embed[size_t(k)], ids));
    }

    // column `i` of a (rows, n) tensor
    auto column = [&](ggml_tensor * t, int i) { return ggml_view_2d(c, t, t->ne[0], 1, t->nb[1], size_t(i) * t->nb[1]); };
    // (d_head, 1, n_heads) attention outputs of the slots, one after the other -> (d_model, n)
    auto gather = [&](std::vector<ggml_tensor *> & outs) {
        ggml_tensor * all = nullptr;
        for (ggml_tensor * o : outs) {
            o   = ggml_cont_2d(c, ggml_permute(c, o, 0, 2, 1, 3), d_model, 1);
            all = all ? ggml_concat(c, all, o, 1) : o;
        }
        return all;
    };
    const float scale = 1.0f / std::sqrt(float(d_head));

    for (size_t l = 0; l < w.dec.size(); ++l) {
        const DecLayer & layer = w.dec[l];

        // self-attention: the slot's keys and values go to its cache at its position
        ggml_tensor * a = layer_norm(c, x, layer.norm_self, p.layer_norm_eps);
        ggml_tensor * q = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, layer.self.q, a), d_head, n_heads, n), in_pos, d_head, p.rope_theta);
        ggml_tensor * k = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, layer.self.k, a), d_head, n_heads, n), in_pos, d_head, p.rope_theta);
        ggml_tensor * v = ggml_mul_mat(c, layer.self.v, a); // (d_model, n)
        q = ggml_reshape_2d(c, q, d_model, n);
        k = ggml_reshape_2d(c, k, d_model, n);
        std::vector<ggml_tensor *> outs;
        for (int i = 0; i < n; ++i) {
            const Slot & st = *slots[size_t(i)];
            const int at = st.n_kv, n_kv = st.n_kv + 1;
            add_root(gr_, gf, ggml_cpy(c, column(k, i), ggml_view_2d(c, st.kv_k[l], d_model, 1, es * size_t(d_model), es * size_t(d_model) * size_t(at))));
            add_root(gr_, gf, ggml_cpy(c, ggml_transpose(c, column(v, i)), ggml_view_2d(c, st.kv_v[l], 1, d_model, es * size_t(n_ctx), es * size_t(at))));
            ggml_tensor * k_all = ggml_view_3d(c, st.kv_k[l], d_head, n_kv, n_heads, es * size_t(d_model), es * size_t(d_head), 0);
            ggml_tensor * v_all = ggml_view_3d(c, st.kv_v[l], n_kv, d_head, n_heads, es * size_t(n_ctx), es * size_t(n_ctx) * size_t(d_head), 0);
            ggml_tensor * qp = ggml_permute(c, ggml_reshape_3d(c, column(q, i), d_head, n_heads, 1), 0, 2, 1, 3); // (dh, 1, H)
            ggml_tensor * kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k_all, qp), nullptr, scale, 0.0f);       // (n_kv, 1, H)
            outs.push_back(ggml_mul_mat(c, v_all, kq));
        }
        x = ggml_add(c, x, ggml_mul_mat(c, layer.self.o, gather(outs)));

        // cross-attention to the slot's text, whose keys and values run_text() left in its caches
        a = layer_norm(c, x, layer.norm_cross, p.layer_norm_eps);
        q = ggml_reshape_3d(c, ggml_mul_mat(c, layer.cross.q, a), d_head, n_heads, n);
        // RMS over d_head, per head, before the rotation (which keeps the norm)
        if (p.cross_qk_norm) q = ggml_rms_norm(c, q, p.qk_norm_eps);
        q = ggml_reshape_2d(c, rope(c, q, in_pos, d_head, p.rope_theta), d_model, n);
        outs.clear();
        for (int i = 0; i < n; ++i) {
            const Slot & st = *slots[size_t(i)];
            ggml_tensor * k_all = ggml_view_3d(c, st.cx_k[l], d_head, st.n_text, n_heads, es * size_t(d_model), es * size_t(d_head), 0);
            ggml_tensor * v_all = ggml_view_3d(c, st.cx_v[l], st.n_text, d_head, n_heads, es * p.max_text, es * p.max_text * size_t(d_head), 0);
            ggml_tensor * qp = ggml_permute(c, ggml_reshape_3d(c, column(q, i), d_head, n_heads, 1), 0, 2, 1, 3);
            ggml_tensor * kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k_all, qp), nullptr, scale, 0.0f); // (n_text, 1, H)
            outs.push_back(ggml_mul_mat(c, v_all, kq));
        }
        x = ggml_add(c, x, ggml_mul_mat(c, layer.cross.o, gather(outs)));

        ggml_tensor * f = layer_norm(c, x, layer.norm_ffn, p.layer_norm_eps);
        x = ggml_add(c, x, feed_forward(c, f, layer.ffn));
    }
    ggml_tensor * out = layer_norm(c, x, w.ln_f, p.layer_norm_eps);
    ggml_set_output(out);
    add_root(gr_, gf, out);

    gr_.alloc(gf);
    std::vector<int32_t> ids(size_t(n) * size_t(1 + K), 0), positions(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int32_t * frame = codes[size_t(i)];
        ids[size_t(i)] = frame ? kSlot : kSoa;
        for (int k = 0; frame && k < K; ++k) ids[size_t(1 + k) * size_t(n) + size_t(i)] = frame[k];
        positions[size_t(i)] = slots[size_t(i)]->n_kv; // the voice at 0 .. V-1, <soa> at V, frame t at V + 1 + t
    }
    set_i32(in_ids, ids);
    set_i32(in_pos, positions);
    gr_.compute(gf);
    std::vector<float> hidden(size_t(n) * size_t(d_model));
    ggml_backend_tensor_get(out, hidden.data(), 0, hidden.size() * sizeof(float));
    for (int i = 0; i < n; ++i) {
        Slot & st = *slots[size_t(i)];
        std::copy(hidden.begin() + std::ptrdiff_t(i) * d_model, hidden.begin() + std::ptrdiff_t(i + 1) * d_model, st.h.begin());
        st.n_kv += 1;
    }
}

void Engine::advance(const std::vector<StepItem> & items) {
    const Params & p = s_.p;
    if (items.empty()) return;
    std::vector<Slot *> slots;
    std::vector<const int32_t *> codes;
    for (const StepItem & item : items) {
        Slot & st = slot_state(item.slot);
        if (st.n_kv < int(p.n_voice_queries) + 1) {
            throw std::logic_error(std::string(kArch) + ": advance() before begin()");
        }
        if (uint32_t(st.n_kv) >= p.n_ctx()) {
            throw std::runtime_error(std::string(kArch) + ": a segment longer than " + std::to_string(p.max_frames) + " frames");
        }
        for (uint32_t k = 0; k < p.num_codebooks; ++k) {
            if (item.codes[k] < 0 || uint32_t(item.codes[k]) >= p.codebook_size) {
                throw std::logic_error(std::string(kArch) + ": code " + std::to_string(item.codes[k]) + " of codebook " +
                                       std::to_string(k) + " outside " + std::to_string(p.codebook_size));
            }
        }
        for (const Slot * other : slots) {
            if (other == &st) throw std::logic_error(std::string(kArch) + ": slot " + std::to_string(item.slot) + " twice in a step");
        }
        slots.push_back(&st);
        codes.push_back(item.codes);
    }
    // a graph holds so many nodes: a slot's attention is some 40 of them a layer
    const size_t most = 32;
    for (size_t first = 0; first < slots.size(); first += most) {
        const size_t last = std::min(slots.size(), first + most);
        run_steps(std::vector<Slot *>(slots.begin() + std::ptrdiff_t(first), slots.begin() + std::ptrdiff_t(last)),
                  std::vector<const int32_t *>(codes.begin() + std::ptrdiff_t(first), codes.begin() + std::ptrdiff_t(last)));
    }
}

void Engine::advance(int slot, const int32_t * codes) {
    advance(std::vector<StepItem>{{slot, codes}});
}

// One depth of the depth decoder and its head, for the `width` requests of a round: depth 0
// takes their global hidden states (d_model floats each) and reads the control head,
// depth d takes the embedding of the channel before it (`ids`, one a request) and reads
// codebook d - 1. `logits`: the head's outputs, request after request. The depths run in
// order, so the cache is causal without a mask. No RoPE here: a learned embedding per depth.
void Engine::local_step(int depth, size_t width_index, const float * hidden, const int32_t * ids, float * logits) {
    const Params & p = s_.p;
    const EngineWeights & w = s_.engine;
    const int      d_model = int(p.d_model), width = widths_[width_index];
    const uint64_t key     = kLocalGraph + uint64_t(width_index) * p.n_depth + uint64_t(depth);
    LocalStep & step = local_[width_index * p.n_depth + size_t(depth)];

    if (!step.gf || gr_.generation(key) != step.generation) {
        ggml_context * c  = gr_.begin(key, 1024);
        ggml_cgraph *  gf = nullptr;
        ggml_tensor * x = nullptr;
        if (depth == 0) {
            step.in_h = ggml_new_tensor_2d(c, GGML_TYPE_F32, d_model, width);
            ggml_set_input(step.in_h);
            x = step.in_h;
        } else {
            step.in_id = ggml_new_tensor_1d(c, GGML_TYPE_I32, width);
            ggml_set_input(step.in_id);
            // depth 1 always takes <slot>: the codebooks do not see the control channel's draw
            x = ggml_get_rows(c, depth == 1 ? w.text_embed : w.audio_embed[size_t(depth - 2)], step.in_id);
        }
        x = ggml_add(c, x, ggml_view_2d(c, w.depth_embed, d_model, 1, w.depth_embed->nb[1], size_t(depth) * w.depth_embed->nb[1]));

        for (size_t i = 0; i < w.loc.size(); ++i) {
            const LocalLayer & l = w.loc[i];
            ggml_tensor * a = layer_norm(c, x, l.norm_attn, p.layer_norm_eps);
            x = ggml_add(c, x, attn_local(gr_, c, gf, l.attn, a, lkv_k_[i], lkv_v_[i], depth, width, int(p.local_n_heads), d_model, int(p.n_depth)));
            ggml_tensor * f = layer_norm(c, x, l.norm_ffn, p.layer_norm_eps);
            x = ggml_add(c, x, feed_forward(c, f, l.ffn));
        }
        ggml_tensor * hid = layer_norm(c, x, w.local_ln_f, p.layer_norm_eps);

        if (depth == 0) {
            // The control head is the text embedding, and only <slot> and <eoa> may be
            // drawn: two rows of it instead of the whole table.
            step.in_ctrl_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, 2);
            ggml_set_input(step.in_ctrl_ids);
            step.logits = ggml_mul_mat(c, ggml_get_rows(c, w.text_embed, step.in_ctrl_ids), hid); // (2, width)
        } else {
            step.logits = ggml_mul_mat(c, w.audio_head[size_t(depth - 1)], hid); // (codebook_size, width)
        }
        ggml_set_output(step.logits);
        add_root(gr_, gf, step.logits);
        gr_.alloc(gf);
        step.gf         = gf;
        step.generation = gr_.generation(key);
    }

    if (depth == 0) {
        ggml_backend_tensor_set(step.in_h, hidden, 0, size_t(d_model) * size_t(width) * sizeof(float));
        set_i32(step.in_ctrl_ids, {kSlot, kEoa});
    } else {
        ggml_backend_tensor_set(step.in_id, ids, 0, size_t(width) * sizeof(int32_t));
    }
    gr_.compute(step.gf);
    ggml_backend_tensor_get(step.logits, logits, 0, ggml_nbytes(step.logits));
}

void Engine::frames(std::vector<FrameItem> & items, const Sampling & sampling) {
    metrics::Span span("frame_decode");
    const Params & p = s_.p;
    if (items.empty() || int(items.size()) > widths_.back()) {
        throw std::logic_error(std::string(kArch) + ": a frame of " + std::to_string(items.size()) + " requests, not 1 to " +
                               std::to_string(widths_.back()));
    }
    const size_t n = items.size();
    size_t width_index = 0;
    while (size_t(widths_[width_index]) < n) ++width_index;
    const size_t width = size_t(widths_[width_index]);

    // the columns past the last request decode zeros: nobody reads them
    std::vector<Slot *> slots;
    std::vector<float> hidden(width * p.d_model, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        Slot & st = slot_state(items[i].slot);
        if (st.n_kv < int(p.n_voice_queries) + 1) throw std::logic_error(std::string(kArch) + ": frame() before begin()");
        for (size_t j = 0; j < i; ++j) {
            if (slots[j] == &st) throw std::logic_error(std::string(kArch) + ": slot " + std::to_string(items[i].slot) + " twice in a frame");
        }
        slots.push_back(&st);
        std::copy(st.h.begin(), st.h.end(), hidden.begin() + std::ptrdiff_t(i * p.d_model));
    }
    std::vector<int>   order;
    std::vector<float> probs;

    // the control channel: <slot> or <eoa>, so top-k is at most 2 and top-p does nothing
    local_step(0, width_index, hidden.data(), nullptr, logits_.data());
    for (size_t i = 0; i < n; ++i) {
        float ctrl[2] = {logits_[2 * i], logits_[2 * i + 1]};
        if (items[i].forbid_eoa) ctrl[1] = -INFINITY;
        items[i].eoa = sample(ctrl, 2, items[i].ctrl_u, sampling.text_temperature, std::min(std::max(sampling.text_topk, 1), 2), 1.0f,
                              order, probs) == 1;
    }

    const int C = int(p.codebook_size);
    std::vector<int32_t> ids(width, kSlot);
    for (uint32_t k = 0; k < p.num_codebooks; ++k) {
        local_step(int(k) + 1, width_index, nullptr, ids.data(), logits_.data());
        for (size_t i = 0; i < n; ++i) {
            FrameItem & item = items[i];
            float *   logits = logits_.data() + i * size_t(C);
            uint8_t * seen   = slots[i]->seen.data() + size_t(k) * p.codebook_size;
            repetition_penalty(logits, C, seen, sampling.audio_repetition_penalty);
            item.codes[k] = sample(logits, C, item.audio_u[k], sampling.audio_temperature, sampling.audio_topk, sampling.audio_topp,
                                   order, probs);
            const int32_t id = item.forced ? item.forced[k] : item.codes[k];
            if (id < 0 || id >= C) {
                throw std::logic_error(std::string(kArch) + ": forced code " + std::to_string(id) + " outside " + std::to_string(C));
            }
            seen[id] = 1;
            ids[i]   = id;
        }
    }
}

bool Engine::frame(int slot, bool forbid_eoa, const Sampling & sampling, float ctrl_u, const float * audio_u, int32_t * codes,
                   const int32_t * forced) {
    std::vector<FrameItem> one = {{slot, forbid_eoa, ctrl_u, audio_u, codes, forced, false}};
    frames(one, sampling);
    return one[0].eoa;
}

} // namespace vwedjat::zerotts_tts_streaming
