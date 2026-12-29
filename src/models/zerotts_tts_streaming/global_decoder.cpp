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
    : s_(s), gr_(gr), slots_(size_t(max_slots)), voices_(s.voices.size()) {
    for (Slot & st : slots_) st.h.assign(s.p.d_model, 0.0f);
}

GlobalDecoder::~GlobalDecoder() {
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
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

// The caches of every slot are one tensor a layer, slot after slot, so that a step reads
// those of the slots it takes in one product. They are some 50 MB a slot at the default
// sizes: a decoder that never runs has none.
void GlobalDecoder::allocate() {
    if (ctx_) return;
    const Params & p = s_.p;
    const int64_t  n = int64_t(slots_.size()) * p.d_model;
    ggml_init_params params = {ggml_tensor_overhead() * 4 * p.n_layers, nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    for (uint32_t i = 0; i < p.n_layers; ++i) {
        kv_k_.push_back(ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, n * p.n_ctx()));
        kv_v_.push_back(ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, n * p.n_ctx()));
        cx_k_.push_back(ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, n * p.max_text));
        cx_v_.push_back(ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, n * p.max_text));
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(gr_.device()));
    if (!buf_) {
        ggml_free(ctx_);
        ctx_ = nullptr;
        kv_k_.clear();
        kv_v_.clear();
        cx_k_.clear();
        cx_v_.clear();
        throw std::runtime_error(std::string(kName) + ": cannot allocate the caches of " + std::to_string(slots_.size()) + " slots on " +
                                 ggml_backend_dev_name(gr_.device()));
    }
    // A step reads the caches of the slots beside those it takes, masked: a place nothing
    // was written to still enters the products, so it must be a number.
    ggml_backend_buffer_clear(buf_, 0);
}

ggml_tensor * GlobalDecoder::own(ggml_context * c, ggml_tensor * cache, int slot) const {
    const int64_t n = ggml_nelements(cache) / int64_t(slots_.size());
    return ggml_view_1d(c, cache, n, size_t(slot) * size_t(n) * sizeof(float));
}

void GlobalDecoder::reset(int slot) {
    check_slot(slot);
    allocate();
    slots_[size_t(slot)].n_kv = 0;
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
    for (const int slot : slots) check_slot(slot);
    allocate();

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
            ggml_tensor * k_own = ggml_view_2d(c, k, d_model, n, k->nb[1], size_t(at) * k->nb[1]);
            ggml_tensor * v_own = ggml_view_2d(c, v, d_model, n, v->nb[1], size_t(at) * v->nb[1]);
            add_root(gr_, gf, ggml_cpy(c, k_own, ggml_view_2d(c, own(c, cx_k_[i], slots[b]), d_model, n, es * size_t(d_model), 0)));
            add_root(gr_, gf, ggml_cpy(c, ggml_transpose(c, v_own), ggml_view_2d(c, own(c, cx_v_[i], slots[b]), n, d_model, es * p.max_text, 0)));
            at += n;
        }
    }
    for (size_t b = 0; b < slots.size(); ++b) slots_[size_t(slots[b])].n_text = lengths[b];
}

void GlobalDecoder::voices(const std::vector<VoiceItem> & items) {
    // Latents are run; a voice of the checkpoint is run the first time and kept, and
    // copied into the slots that take it after.
    std::vector<int> copy_to, copy_of;
    for (const VoiceItem & item : items) {
        check_slot(item.slot);
        allocate();
        if (item.preset < 0) {
            run_voice(item.slot, item.latents);
        } else if (!voices_[size_t(item.preset)].ctx) {
            run_voice(item.slot, s_.voices[size_t(item.preset)].latents.data());
            copy_voices({item.slot}, {item.preset}, /*save =*/ true);
        } else {
            copy_to.push_back(item.slot);
            copy_of.push_back(item.preset);
        }
    }
    if (!copy_to.empty()) copy_voices(copy_to, copy_of, /*save =*/ false);
}

void GlobalDecoder::run_voice(int slot, const float * voice) {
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
        x = ggml_add(c, x, attn_cached(gr_, c, gf, l.self, a, own(c, kv_k_[i], slot), own(c, kv_v_[i], slot), in_pos, V, /*kv_head =*/ 0,
                                       /*n_kv =*/ V, int(p.n_heads), d_model, int(p.n_ctx()), p.rope_theta));
        ggml_tensor * f = layer_norm(c, x, l.norm_ffn, p.layer_norm_eps);
        x = ggml_add(c, x, feed_forward(c, f, l.ffn));
    }
    add_root(gr_, gf, x);

    gr_.alloc(gf);
    ggml_backend_tensor_set(in_x, voice, 0, size_t(d_model) * size_t(V) * sizeof(float));
    set_i32(in_pos, iota(V));
    gr_.compute(gf);
    slots_[size_t(slot)].n_kv = V;
}

// The keys and values of the voice's positions are the first n_voice_queries of a slot's
// part of a layer's caches: the keys position-major, the values transposed, as
// attn_cached() leaves them.
void GlobalDecoder::copy_voices(const std::vector<int> & slots, const std::vector<int> & presets, bool save) {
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
            ggml_tensor * k_slot  = ggml_view_1d(c, own(c, kv_k_[l], slots[i]), d_model * V, 0);
            ggml_tensor * v_slot  = ggml_view_2d(c, own(c, kv_v_[l], slots[i]), V, d_model, es * size_t(p.n_ctx()), 0);
            ggml_tensor * v_voice = ggml_view_2d(c, voice.v[l], V, d_model, es * size_t(V), 0);
            add_root(gr_, gf, save ? ggml_cpy(c, k_slot, voice.k[l]) : ggml_cpy(c, voice.k[l], k_slot));
            add_root(gr_, gf, save ? ggml_cpy(c, v_slot, v_voice) : ggml_cpy(c, v_voice, v_slot));
        }
    }
    gr_.alloc(gf);
    gr_.compute(gf);
    if (!save) {
        for (const int slot : slots) slots_[size_t(slot)].n_kv = int(V);
    }
}

void GlobalDecoder::soa(const std::vector<int> & slots) {
    for (const int slot : slots) check_slot(slot);
    run_steps(slots, std::vector<const int32_t *>(slots.size(), nullptr));
}

// One decoder position of each of `slots`, at the slot's n_kv: <soa> when the `codes` are
// null, else a frame as <slot> plus the sum of its codebook embeddings.
void GlobalDecoder::run_steps(const std::vector<int> & slots, const std::vector<const int32_t *> & codes) {
    if (slots.empty()) return;
    // all the slots feed a frame back, or all are at their <soa>
    const bool frames = codes[0] != nullptr;
    for (const int32_t * frame : codes) {
        if ((frame != nullptr) != frames) throw std::logic_error(std::string(kName) + ": frames and <soa> in one step");
    }
    // A graph takes a range of slots, since their caches follow each other. The slots
    // between two that step ride along, as long as a range holds no more of them than of
    // slots that step: a column more costs a GPU next to nothing and a CPU its arithmetic,
    // and a graph more costs a pass through the weights.
    std::vector<size_t> order(slots.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return slots[a] < slots[b]; });
    for (size_t first = 0; first < order.size();) {
        const int lo = slots[order[first]];
        size_t last = first + 1;
        for (; last < order.size(); ++last) {
            const int stepping = int(last - first) + 1, width = slots[order[last]] - lo + 1;
            if (width - stepping > stepping) break;
        }
        std::vector<const int32_t *> columns(size_t(slots[order[last - 1]] - lo + 1), nullptr);
        std::vector<char>            steps(columns.size(), 0);
        for (size_t i = first; i < last; ++i) {
            columns[size_t(slots[order[i]] - lo)] = codes[order[i]];
            steps[size_t(slots[order[i]] - lo)]   = 1;
        }
        run_range(lo, steps, columns, frames);
        first = last;
    }
}

// A step of the slots lo, lo + 1, ...: a column each. The products with the weights and
// the two attentions take all the columns at once; a column attends to its own slot's
// caches, up to its own position and over its own text, and a mask hides the rest of what
// the longest of them reads. `steps[j]`: column j's slot steps. A column whose slot does
// not is computed and thrown away: its keys and values go where its slot writes next, a
// place nothing reads before the slot has written it.
void GlobalDecoder::run_range(int lo, const std::vector<char> & steps, const std::vector<const int32_t *> & codes, bool frames) {
    metrics::Span span("decoder_step");
    const Params & p = s_.p;
    const BackboneWeights & w = s_.backbone;
    const int    d_model = int(p.d_model), n_heads = int(p.n_heads), d_head = d_model / n_heads, K = int(p.num_codebooks);
    const int    n = int(steps.size()), n_ctx = int(p.n_ctx()), max_text = int(p.max_text);
    const size_t es = sizeof(float), own_kv = es * size_t(d_model) * size_t(n_ctx), own_cx = es * size_t(d_model) * size_t(max_text);

    // where a column writes, and how far the columns read: the longest of them
    std::vector<int> at(static_cast<size_t>(n)), n_text(static_cast<size_t>(n));
    int  n_kv = 1, n_cx = 1;
    for (int j = 0; j < n; ++j) {
        const Slot & st = slots_[size_t(lo + j)];
        at[size_t(j)]     = steps[size_t(j)] ? st.n_kv : std::min(st.n_kv, n_ctx - 1);
        n_text[size_t(j)] = steps[size_t(j)] ? st.n_text : 1;
        if (steps[size_t(j)]) n_kv = std::max(n_kv, st.n_kv + 1);
        n_cx = std::max(n_cx, n_text[size_t(j)]);
    }
    // no mask where every column reads all of it: the slots that began together
    bool mask_kv = false, mask_cx = false;
    for (int j = 0; j < n; ++j) {
        mask_kv = mask_kv || !steps[size_t(j)] || at[size_t(j)] + 1 != n_kv;
        mask_cx = mask_cx || !steps[size_t(j)] || n_text[size_t(j)] != n_cx;
    }

    ggml_context * c  = gr_.begin(kStepGraph);
    ggml_cgraph *  gf = nullptr;
    ggml_tensor * in_ids    = ggml_new_tensor_2d(c, GGML_TYPE_I32, n, 1 + K); // the control token, then a code per codebook
    ggml_tensor * in_pos    = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    ggml_tensor * in_k_rows = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);                    // a column's row of the key caches
    ggml_tensor * in_v_rows = ggml_new_tensor_1d(c, GGML_TYPE_I64, int64_t(n) * d_model); // its elements of the value caches
    ggml_tensor * in_mask_kv = mask_kv ? ggml_new_tensor_4d(c, GGML_TYPE_F32, n_kv, 1, 1, n) : nullptr;
    ggml_tensor * in_mask_cx = mask_cx ? ggml_new_tensor_4d(c, GGML_TYPE_F32, n_cx, 1, 1, n) : nullptr;
    for (ggml_tensor * in : {in_ids, in_pos, in_k_rows, in_v_rows, in_mask_kv, in_mask_cx}) {
        if (in) ggml_set_input(in);
    }

    ggml_tensor * x = ggml_get_rows(c, w.text_embed, ggml_view_1d(c, in_ids, n, 0)); // (d, n)
    for (int k = 0; frames && k < K; ++k) {
        ggml_tensor * ids = ggml_view_1d(c, in_ids, n, size_t(1 + k) * size_t(n) * sizeof(int32_t));
        x = ggml_add(c, x, ggml_get_rows(c, w.audio_embed[size_t(k)], ids));
    }

    const float   scale  = 1.0f / std::sqrt(float(d_head));
    const int64_t n_rows = int64_t(slots_.size()) * n_ctx; // of a key cache: a position of a slot
    // The attention of every column over its slot's part of a cache: (d_head, 1, n_heads, n) -> (d_model, n)
    auto attend = [&](ggml_tensor * q, ggml_tensor * k_cache, ggml_tensor * v_cache, int n_read, int n_own, size_t own, ggml_tensor * mask) {
        ggml_tensor * k_all = ggml_view_4d(c, k_cache, d_head, n_read, n_heads, n, es * size_t(d_model), es * size_t(d_head), own, size_t(lo) * own);
        ggml_tensor * v_all = ggml_view_4d(c, v_cache, n_read, d_head, n_heads, n, es * size_t(n_own), es * size_t(n_own) * size_t(d_head), own,
                                           size_t(lo) * own);
        ggml_tensor * kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k_all, ggml_reshape_4d(c, q, d_head, 1, n_heads, n)), mask, scale, 0.0f);
        return ggml_reshape_2d(c, ggml_mul_mat(c, v_all, kq), d_model, n); // (d_head, 1, n_heads, n): the heads in order
    };

    for (size_t l = 0; l < w.dec.size(); ++l) {
        const DecLayer & layer = w.dec[l];

        // self-attention: a column's keys and values go to its slot's cache at its position
        ggml_tensor * a = layer_norm(c, x, layer.norm_self, p.layer_norm_eps);
        ggml_tensor * q = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, layer.self.q, a), d_head, n_heads, n), in_pos, d_head, p.rope_theta);
        ggml_tensor * k = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, layer.self.k, a), d_head, n_heads, n), in_pos, d_head, p.rope_theta);
        ggml_tensor * v = ggml_mul_mat(c, layer.self.v, a); // (d_model, n)
        add_root(gr_, gf, ggml_set_rows(c, ggml_reshape_2d(c, kv_k_[l], d_model, n_rows), ggml_reshape_2d(c, k, d_model, n), in_k_rows));
        add_root(gr_, gf, ggml_set_rows(c, ggml_reshape_2d(c, kv_v_[l], 1, n_rows * d_model), ggml_reshape_2d(c, v, 1, int64_t(n) * d_model),
                                        in_v_rows));
        x = ggml_add(c, x, ggml_mul_mat(c, layer.self.o, attend(q, kv_k_[l], kv_v_[l], n_kv, n_ctx, own_kv, in_mask_kv)));

        // cross-attention to the slot's text, whose keys and values cache_text() left in its caches
        a = layer_norm(c, x, layer.norm_cross, p.layer_norm_eps);
        q = ggml_reshape_3d(c, ggml_mul_mat(c, layer.cross.q, a), d_head, n_heads, n);
        // RMS over d_head, per head, before the rotation (which keeps the norm)
        if (p.cross_qk_norm) q = ggml_rms_norm(c, q, p.qk_norm_eps);
        q = rope(c, q, in_pos, d_head, p.rope_theta);
        x = ggml_add(c, x, ggml_mul_mat(c, layer.cross.o, attend(q, cx_k_[l], cx_v_[l], n_cx, max_text, own_cx, in_mask_cx)));

        ggml_tensor * f = layer_norm(c, x, layer.norm_ffn, p.layer_norm_eps);
        x = ggml_add(c, x, feed_forward(c, f, layer.ffn));
    }
    ggml_tensor * out = layer_norm(c, x, w.ln_f, p.layer_norm_eps);
    ggml_set_output(out);
    add_root(gr_, gf, out);

    gr_.alloc(gf);
    std::vector<int32_t> ids(size_t(n) * size_t(1 + K), 0), positions(static_cast<size_t>(n), 0);
    std::vector<int64_t> k_rows(static_cast<size_t>(n)), v_rows(size_t(n) * size_t(d_model));
    for (int j = 0; j < n; ++j) {
        const int32_t * frame = codes[size_t(j)];
        ids[size_t(j)] = frame ? kSlot : kSoa;
        for (int k = 0; frame && k < K; ++k) ids[size_t(1 + k) * size_t(n) + size_t(j)] = frame[k];
        // the voice at 0 .. V-1, <soa> at V, frame t at V + 1 + t
        if (steps[size_t(j)]) positions[size_t(j)] = at[size_t(j)];
        // keys position-major, values transposed: element i of position p at i * n_ctx + p
        const int64_t slot = lo + j;
        k_rows[size_t(j)] = slot * n_ctx + at[size_t(j)];
        for (int i = 0; i < d_model; ++i) v_rows[size_t(j) * size_t(d_model) + size_t(i)] = (slot * d_model + i) * n_ctx + at[size_t(j)];
    }
    set_i32(in_ids, ids);
    set_i32(in_pos, positions);
    ggml_backend_tensor_set(in_k_rows, k_rows.data(), 0, k_rows.size() * sizeof(int64_t));
    ggml_backend_tensor_set(in_v_rows, v_rows.data(), 0, v_rows.size() * sizeof(int64_t));
    // a column reads what its slot holds; one that does not step, its first place only
    auto set_mask = [&](ggml_tensor * mask, int n_read, const std::vector<int> & reads) {
        std::vector<float> m(size_t(n_read) * size_t(n), -INFINITY);
        for (int j = 0; j < n; ++j) std::fill_n(m.begin() + std::ptrdiff_t(j) * n_read, reads[size_t(j)], 0.0f);
        ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(float));
    };
    if (in_mask_kv) {
        std::vector<int> reads(static_cast<size_t>(n));
        for (int j = 0; j < n; ++j) reads[size_t(j)] = steps[size_t(j)] ? at[size_t(j)] + 1 : 1;
        set_mask(in_mask_kv, n_kv, reads);
    }
    if (in_mask_cx) set_mask(in_mask_cx, n_cx, n_text);
    gr_.compute(gf);
    std::vector<float> hidden(size_t(n) * size_t(d_model));
    ggml_backend_tensor_get(out, hidden.data(), 0, hidden.size() * sizeof(float));
    for (int j = 0; j < n; ++j) {
        if (!steps[size_t(j)]) continue;
        Slot & st = slots_[size_t(lo + j)];
        std::copy(hidden.begin() + std::ptrdiff_t(j) * d_model, hidden.begin() + std::ptrdiff_t(j + 1) * d_model, st.h.begin());
        st.n_kv += 1;
    }
}

void GlobalDecoder::advance(const std::vector<StepItem> & items) {
    const Params & p = s_.p;
    if (items.empty()) return;
    std::vector<int>             slots;
    std::vector<const int32_t *> codes;
    for (const StepItem & item : items) {
        check_slot(item.slot);
        const Slot & st = slots_[size_t(item.slot)];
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
        for (const int other : slots) {
            if (other == item.slot) throw std::logic_error(std::string(kName) + ": slot " + std::to_string(item.slot) + " twice in a step");
        }
        slots.push_back(item.slot);
        codes.push_back(item.codes);
    }
    run_steps(slots, codes);
}

} // namespace vwedjat::zerotts_tts_streaming
