// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// The ZeroTTS global decoder: causal self-attention over [voice | <soa> | frames] through
// a cache, and cross-attention to the segment's text, both with RoPE. backbone.cpp has the
// layout of the tensors and of the caches.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vwedjat::zerotts_tts_streaming {
namespace {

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

std::vector<int32_t> iota(int n) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    std::iota(v.begin(), v.end(), 0);
    return v;
}

} // namespace

GlobalDecoder::GlobalDecoder(const Shared & s, GraphRunner & gr, int max_slots)
    : s_(s), gr_(gr), slots_(size_t(max_slots)), voices_(s.voices.size()) {}

GlobalDecoder::~GlobalDecoder() {
    for (Slot & st : slots_) {
        if (st.buf) ggml_backend_buffer_free(st.buf);
        if (st.ctx) ggml_free(st.ctx);
    }
    for (VoiceCache & voice : voices_) {
        if (voice.buf) ggml_backend_buffer_free(voice.buf);
        if (voice.ctx) ggml_free(voice.ctx);
    }
}

size_t GlobalDecoder::slot_bytes(const Params & p) {
    // per layer: the keys and values of its own positions, and the text's
    return size_t(p.n_layers) * 2 * p.d_model * (size_t(p.n_ctx()) + p.max_text) * sizeof(float);
}

void GlobalDecoder::check_slot(int slot) const {
    if (slot < 0 || size_t(slot) >= slots_.size()) {
        throw std::logic_error(std::string(kName) + ": slot " + std::to_string(slot) + " of " + std::to_string(slots_.size()));
    }
}

// A slot's caches are some 50 MB at the default sizes, so a slot that never runs has none.
GlobalDecoder::Slot & GlobalDecoder::slot_state(int slot) {
    check_slot(slot);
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
        throw std::runtime_error(std::string(kName) + ": cannot allocate the caches of slot " + std::to_string(slot) + " on " +
                                 ggml_backend_dev_name(gr_.device()));
    }
    st.h.assign(p.d_model, 0.0f);
    return st;
}

void GlobalDecoder::reset(int slot) {
    slot_state(slot).n_kv = 0;
}

bool GlobalDecoder::begun(int slot) const {
    check_slot(slot);
    return slots_[size_t(slot)].n_kv >= int(s_.p.n_voice_queries) + 1;
}

int GlobalDecoder::n_frames(int slot) const {
    const Slot & st = slots_.at(size_t(slot));
    return std::max(0, st.n_kv - int(s_.p.n_voice_queries) - 1);
}

const std::vector<float> & GlobalDecoder::hidden(int slot) const {
    return slots_.at(size_t(slot)).h;
}

void GlobalDecoder::cache_text(ggml_context * c, ggml_cgraph *& gf, ggml_tensor * states, ggml_tensor * pos, const std::vector<int> & slots,
                               const std::vector<int> & lengths) {
    const Params & p = s_.p;
    const BackboneWeights & w = s_.backbone;
    const int    d_model = int(p.d_model), n_heads = int(p.n_heads), d_head = d_model / n_heads;
    const size_t es      = sizeof(float);
    int n_all = 0; // tokens of every segment
    for (const int n : lengths) n_all += n;

    for (size_t i = 0; i < w.dec.size(); ++i) {
        const DecLayer & l = w.dec[i];
        ggml_tensor * ctx = layer_norm(c, states, l.norm_context, p.layer_norm_eps);
        ggml_tensor * k   = ggml_reshape_3d(c, ggml_mul_mat(c, l.cross.k, ctx), d_head, n_heads, n_all);
        if (p.cross_qk_norm) k = ggml_rms_norm(c, k, p.qk_norm_eps);
        k = ggml_reshape_2d(c, rope(c, k, pos, d_head, p.rope_theta), d_model, n_all);
        ggml_tensor * v = ggml_mul_mat(c, l.cross.v, ctx); // (d, tokens)

        int at = 0;
        for (size_t b = 0; b < slots.size(); ++b) {
            const int n = lengths[b];
            Slot & st = slot_state(slots[b]);
            ggml_tensor * k_own = ggml_view_2d(c, k, d_model, n, k->nb[1], size_t(at) * k->nb[1]);
            ggml_tensor * v_own = ggml_view_2d(c, v, d_model, n, v->nb[1], size_t(at) * v->nb[1]);
            add_root(gr_, gf, ggml_cpy(c, k_own, ggml_view_2d(c, st.cx_k[i], d_model, n, es * size_t(d_model), 0)));
            add_root(gr_, gf, ggml_cpy(c, ggml_transpose(c, v_own), ggml_view_2d(c, st.cx_v[i], n, d_model, es * p.max_text, 0)));
            at += n;
        }
    }
    for (size_t b = 0; b < slots.size(); ++b) slot_state(slots[b]).n_text = lengths[b];
}

void GlobalDecoder::voices(const std::vector<VoiceItem> & items) {
    // Latents are run; a voice of the checkpoint is run the first time and kept, and
    // copied into the slots that take it after.
    std::vector<Slot *> copy_to;
    std::vector<int>    copy_of;
    for (const VoiceItem & item : items) {
        Slot & st = slot_state(item.slot);
        if (item.preset < 0) {
            run_voice(st, item.latents);
        } else if (!voices_[size_t(item.preset)].ctx) {
            run_voice(st, s_.voices[size_t(item.preset)].latents.data());
            copy_voices({&st}, {item.preset}, /*save =*/ true);
        } else {
            copy_to.push_back(&st);
            copy_of.push_back(item.preset);
        }
    }
    if (!copy_to.empty()) copy_voices(copy_to, copy_of, /*save =*/ false);
}

void GlobalDecoder::run_voice(Slot & st, const float * voice) {
    metrics::Span span("voice_prefix");
    const Params & p = s_.p;
    const BackboneWeights & w = s_.backbone;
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
void GlobalDecoder::copy_voices(const std::vector<Slot *> & slots, const std::vector<int> & presets, bool save) {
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
            throw std::runtime_error(std::string(kName) + ": cannot allocate the caches of voice '" + s_.voices[size_t(preset)].name +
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

void GlobalDecoder::soa(const std::vector<int> & slots) {
    std::vector<Slot *> states;
    for (const int slot : slots) states.push_back(&slot_state(slot));
    run_steps(states, std::vector<const int32_t *>(states.size(), nullptr));
}

// One decoder position of each of `slots`, at the slot's n_kv: <soa> when the `codes` are
// null, else a frame as <slot> plus the sum of its codebook embeddings. The products with
// the weights take all the slots at once; the attention of a slot is its own, over its
// caches up to its position and over its text.
void GlobalDecoder::run_steps(const std::vector<Slot *> & slots, const std::vector<const int32_t *> & codes) {
    metrics::Span span("decoder_step");
    const Params & p = s_.p;
    const BackboneWeights & w = s_.backbone;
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
        if ((frame != nullptr) != frames) throw std::logic_error(std::string(kName) + ": frames and <soa> in one step");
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

        // cross-attention to the slot's text, whose keys and values cache_text() left in its caches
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

void GlobalDecoder::advance(const std::vector<StepItem> & items) {
    const Params & p = s_.p;
    if (items.empty()) return;
    std::vector<Slot *> slots;
    std::vector<const int32_t *> codes;
    for (const StepItem & item : items) {
        Slot & st = slot_state(item.slot);
        if (st.n_kv < int(p.n_voice_queries) + 1) {
            throw std::logic_error(std::string(kName) + ": advance() before begin()");
        }
        if (uint32_t(st.n_kv) >= p.n_ctx()) {
            throw std::runtime_error(std::string(kName) + ": a segment longer than " + std::to_string(p.max_frames) + " frames");
        }
        for (uint32_t k = 0; k < p.num_codebooks; ++k) {
            if (item.codes[k] < 0 || uint32_t(item.codes[k]) >= p.codebook_size) {
                throw std::logic_error(std::string(kName) + ": code " + std::to_string(item.codes[k]) + " of codebook " +
                                       std::to_string(k) + " outside " + std::to_string(p.codebook_size));
            }
        }
        for (const Slot * other : slots) {
            if (other == &st) throw std::logic_error(std::string(kName) + ": slot " + std::to_string(item.slot) + " twice in a step");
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

} // namespace vwedjat::zerotts_tts_streaming
