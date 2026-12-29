// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// The ZeroTTS depth decoder: the channels of one frame, one depth after the other, each
// attending to the depths before it through a cache that holds only that frame, and the
// draw of each channel. backbone.cpp has the layout of the tensors and of the caches.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vwedjat::zerotts_tts_streaming {
namespace {

// Self-attention of the depth decoder for `width` requests at once, each at depth `depth`
// of its own frame: one token a request. The caches hold n_depth positions a request,
// request after request, laid out as the global decoder's. No RoPE.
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
    ggml_tensor * out = ggml_reshape_2d(c, ggml_mul_mat(c, v_all, kq), d_model, width); // (dh, 1, H, width): the heads in order
    return ggml_mul_mat(c, w.o, out);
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

DepthDecoder::DepthDecoder(const Shared & s, GraphRunner & gr, int max_slots, int max_batch)
    : s_(s), gr_(gr), seen_(size_t(max_slots)) {
    const Params & p = s_.p;
    if (max_batch < 1) throw std::logic_error(std::string(kName) + ": batches of " + std::to_string(max_batch) + " requests");
    // a round of n requests runs at the first of these widths that holds them: a graph per
    // depth and width stays built, and a column more costs next to nothing
    for (int w = 1; w < max_batch; w *= 2) widths_.push_back(w);
    widths_.push_back(max_batch);
    ggml_init_params params = {ggml_tensor_overhead() * 2 * p.local_n_layers, nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    for (uint32_t i = 0; i < p.local_n_layers; ++i) {
        kv_k_.push_back(ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, int64_t(p.d_model) * p.n_depth * max_batch));
        kv_v_.push_back(ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, int64_t(p.d_model) * p.n_depth * max_batch));
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(gr_.device()));
    if (!buf_) {
        ggml_free(ctx_);
        throw std::runtime_error(std::string(kName) + ": cannot allocate the depth decoder's cache on " +
                                 ggml_backend_dev_name(gr_.device()));
    }
    steps_.resize(size_t(p.n_depth) * widths_.size());
    logits_.resize(std::max<size_t>(p.codebook_size, 2) * size_t(max_batch));
}

DepthDecoder::~DepthDecoder() {
    ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

void DepthDecoder::reset(int slot) {
    if (slot < 0 || size_t(slot) >= seen_.size()) {
        throw std::logic_error(std::string(kName) + ": slot " + std::to_string(slot) + " of " + std::to_string(seen_.size()));
    }
    seen_[size_t(slot)].assign(size_t(s_.p.num_codebooks) * s_.p.codebook_size, 0);
}

// One depth of the depth decoder and its head, for the `width` requests of a round: depth 0
// takes their global hidden states (d_model floats each) and reads the control head,
// depth d takes the embedding of the channel before it (`ids`, one a request) and reads
// codebook d - 1. `logits`: the head's outputs, request after request. The depths run in
// order, so the cache is causal without a mask. No RoPE here: a learned embedding per depth.
void DepthDecoder::step(int depth, size_t width_index, const float * hidden, const int32_t * ids, float * logits) {
    const Params & p = s_.p;
    const BackboneWeights & w = s_.backbone;
    const int      d_model = int(p.d_model), width = widths_[width_index];
    const uint64_t key     = kLocalGraph + uint64_t(width_index) * p.n_depth + uint64_t(depth);
    Step & step = steps_[width_index * p.n_depth + size_t(depth)];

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
            x = ggml_add(c, x, attn_local(gr_, c, gf, l.attn, a, kv_k_[i], kv_v_[i], depth, width, int(p.local_n_heads), d_model, int(p.n_depth)));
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

void DepthDecoder::frames(std::vector<FrameItem> & items, const std::vector<const float *> & hidden, const Sampling & sampling) {
    metrics::Span span("frame_decode");
    const Params & p = s_.p;
    if (items.empty() || int(items.size()) > widths_.back()) {
        throw std::logic_error(std::string(kName) + ": a frame of " + std::to_string(items.size()) + " requests, not 1 to " +
                               std::to_string(widths_.back()));
    }
    const size_t n = items.size();
    if (hidden.size() != n) {
        throw std::logic_error(std::string(kName) + ": " + std::to_string(hidden.size()) + " hidden states for a frame of " +
                               std::to_string(n) + " requests");
    }
    size_t width_index = 0;
    while (size_t(widths_[width_index]) < n) ++width_index;
    const size_t width = size_t(widths_[width_index]);

    // the columns past the last request decode zeros: nobody reads them
    std::vector<float> h(width * p.d_model, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const int slot = items[i].slot;
        if (slot < 0 || size_t(slot) >= seen_.size() || seen_[size_t(slot)].empty()) {
            throw std::logic_error(std::string(kName) + ": a frame of slot " + std::to_string(slot) + ", where no segment has begun");
        }
        for (size_t j = 0; j < i; ++j) {
            if (items[j].slot == slot) throw std::logic_error(std::string(kName) + ": slot " + std::to_string(slot) + " twice in a frame");
        }
        std::copy(hidden[i], hidden[i] + p.d_model, h.begin() + std::ptrdiff_t(i * p.d_model));
    }
    std::vector<int>   order;
    std::vector<float> probs;

    // the control channel: <slot> or <eoa>, so top-k is at most 2 and top-p does nothing
    step(0, width_index, h.data(), nullptr, logits_.data());
    for (size_t i = 0; i < n; ++i) {
        float ctrl[2] = {logits_[2 * i], logits_[2 * i + 1]};
        if (items[i].forbid_eoa) ctrl[1] = -INFINITY;
        items[i].eoa = sample(ctrl, 2, items[i].ctrl_u, sampling.text_temperature, std::min(std::max(sampling.text_topk, 1), 2), 1.0f,
                              order, probs) == 1;
    }

    const int C = int(p.codebook_size);
    std::vector<int32_t> ids(width, kSlot);
    for (uint32_t k = 0; k < p.num_codebooks; ++k) {
        step(int(k) + 1, width_index, nullptr, ids.data(), logits_.data());
        for (size_t i = 0; i < n; ++i) {
            FrameItem & item = items[i];
            float *   logits = logits_.data() + i * size_t(C);
            uint8_t * seen   = seen_[size_t(item.slot)].data() + size_t(k) * p.codebook_size;
            repetition_penalty(logits, C, seen, sampling.audio_repetition_penalty);
            item.codes[k] = sample(logits, C, item.audio_u[k], sampling.audio_temperature, sampling.audio_topk, sampling.audio_topp,
                                   order, probs);
            const int32_t id = item.forced ? item.forced[k] : item.codes[k];
            if (id < 0 || id >= C) {
                throw std::logic_error(std::string(kName) + ": forced code " + std::to_string(id) + " outside " + std::to_string(C));
            }
            seen[id] = 1;
            ids[i]   = id;
        }
    }
}

} // namespace vwedjat::zerotts_tts_streaming
