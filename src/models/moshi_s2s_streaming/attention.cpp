// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// Streaming attention of Moshi's transformers (moshi/modules/transformer.py): one query
// per call against a ring of keys and values per slot, plus the device state helpers
// the networks of this folder share.

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vwedjat::moshi_s2s_streaming {

StateBuffer::StateBuffer(size_t max_tensors) {
    ggml_init_params params = {ggml_tensor_overhead() * (max_tensors + 1), nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    if (!ctx_) throw std::runtime_error("moshi-s2s-streaming: cannot create a ggml context for the state");
}

StateBuffer::~StateBuffer() {
    if (buf_) ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

void StateBuffer::allocate(ggml_backend_dev_t device, const std::string & what) {
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(device));
    if (!buf_) {
        throw std::runtime_error("moshi-s2s-streaming: cannot allocate " + what + " on " + ggml_backend_dev_name(device));
    }
    ggml_backend_buffer_clear(buf_, 0);
}

size_t StateBuffer::bytes() const { return buf_ ? ggml_backend_buffer_get_size(buf_) : 0; }

KvCache KvCache::create(ggml_context * ctx, int layers, int64_t dim, int heads, int capacity, int slots) {
    if (heads <= 0 || dim % (2 * heads) != 0) {
        throw std::runtime_error("moshi-s2s-streaming: attention width " + std::to_string(dim) + " is not split into " +
                                 std::to_string(heads) + " heads of an even size");
    }
    KvCache c;
    c.heads    = heads;
    c.capacity = capacity;
    for (int i = 0; i < layers; ++i) {
        c.k.push_back(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim / heads, heads, capacity, slots));
        c.v.push_back(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim / heads, heads, capacity, slots));
    }
    return c;
}

ggml_tensor * attention(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * qkv, const KvCache & cache,
                        size_t layer, int slot, int64_t offset, ggml_tensor * rope_pos, ggml_tensor * mask) {
    const int64_t dim = qkv->ne[0] / 3, heads = cache.heads, width = dim / heads;
    const int64_t length = std::min<int64_t>(offset + 1, cache.capacity);
    auto part = [&](int n) {
        return ggml_view_2d(ctx, qkv, width, heads, size_t(width) * sizeof(float), size_t(n * dim) * sizeof(float));
    };
    ggml_tensor * q = part(0), * k = part(1), * v = part(2);
    if (rope_pos) {
        q = ggml_rope(ctx, q, rope_pos, int(width), 0);
        k = ggml_rope(ctx, k, rope_pos, int(width), 0);
    }
    // Store this position, then read every position stored so far. The store is in the
    // graph before the read, and the nodes run in order.
    auto update = [&](ggml_tensor * store, ggml_tensor * row) {
        const size_t base = size_t(slot) * store->nb[3];
        ggml_tensor * dst = ggml_view_2d(ctx, store, width, heads, store->nb[1],
                                         base + size_t(offset % cache.capacity) * store->nb[2]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, row, dst));
        return ggml_view_3d(ctx, store, width, heads, length, store->nb[1], store->nb[2], base);
    };
    ggml_tensor * keys   = update(cache.k[layer], k);
    ggml_tensor * values = update(cache.v[layer], v);
    ggml_tensor * scores = ggml_mul_mat(ctx, ggml_permute(ctx, keys, 0, 2, 1, 3), ggml_reshape_3d(ctx, q, width, 1, heads));
    if (mask) scores = ggml_add(ctx, scores, mask);
    ggml_tensor * probs = ggml_soft_max(ctx, ggml_scale(ctx, scores, 1.0f / std::sqrt(float(width))));
    ggml_tensor * vt    = ggml_cont(ctx, ggml_permute(ctx, values, 1, 2, 0, 3));
    return ggml_reshape_1d(ctx, ggml_mul_mat(ctx, vt, probs), dim);
}

ggml_tensor * GraphInputs::i32(ggml_context * ctx, int32_t value) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_input(t);
    i32_.push_back({t, {value}});
    return t;
}

ggml_tensor * GraphInputs::f32(ggml_context * ctx, std::vector<float> values) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, int64_t(values.size()));
    ggml_set_input(t);
    f32_.push_back({t, std::move(values)});
    return t;
}

void GraphInputs::upload() {
    for (auto & [t, data] : i32_) ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    for (auto & [t, data] : f32_) ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    i32_.clear();
    f32_.clear();
}

} // namespace vwedjat::moshi_s2s_streaming
