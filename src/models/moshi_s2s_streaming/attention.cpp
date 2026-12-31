// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// Streaming attention of Moshi's transformers (moshi/modules/transformer.py): one query
// per row against a ring of keys and values per slot, plus the device state helpers
// the networks of this folder share.

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

AttentionBatch::AttentionBatch(ggml_context * ctx, GraphInputs & in, const KvCache & cache,
                               const std::vector<Row> & rows, bool rope, bool first_of_pair) {
    const int cap = cache.capacity;
    first_slot = rows.front().slot;
    bool contiguous = true;
    std::vector<int32_t> destinations, positions;
    for (const auto & row : rows) {
        contiguous &= row.slot == first_slot + int(destinations.size());
        destinations.push_back(int32_t(row.slot * cap + row.position % cap));
        length = std::max(length, std::min<int64_t>(row.position + 1, cap));
        if (rope) positions.push_back(int32_t(row.position));
    }
    writes = in.i32(ctx, std::move(destinations));
    if (rope) rope_pos = in.i32(ctx, std::move(positions));

    // CUDA changes reduction order with the KV width, so even masked padding
    // from a longer neighbour can change a greedy token. Round short prefixes
    // to powers of two, then use full reduction tiles (256 threads reading
    // pairs). DepFormer always has equal lengths and needs no padding.
    if (rope && cache.k.front()->buffer && !ggml_backend_buffer_is_host(cache.k.front()->buffer)) {
        const int64_t tile = length <= 128 ? 128 : length <= 256 ? 256 : 512;
        length = std::min<int64_t>(cap, ((length + tile - 1) / tile) * tile);
    }
    std::vector<float> padding;
    std::vector<int32_t> sources;
    for (size_t b = 0; b < rows.size(); ++b) {
        const auto & row = rows[b];
        if (!contiguous) {
            for (int j = 0; j < length; ++j) sources.push_back(row.slot * cap + j);
        }
        // Mimi writes both keys before either query in the reference. At
        // wraparound the second write invalidates a key for the first query.
        const bool wrap = first_of_pair && row.position >= cap;
        if (row.position + 1 >= length && !wrap) continue;
        if (padding.empty()) padding.resize(rows.size() * length);
        auto * start = padding.data() + b * length;
        const float masked = -std::numeric_limits<float>::infinity();
        if (wrap) start[(row.position + 1) % cap] = masked;
        else std::fill(start + row.position + 1, start + length, masked);
    }
    if (!sources.empty()) reads = in.i32(ctx, std::move(sources));
    if (!padding.empty()) mask = ggml_reshape_4d(ctx, in.f32(ctx, std::move(padding)), length, 1, 1, rows.size());
}

ggml_tensor * attention(ggml_context * ctx, ggml_tensor * qkv, const KvCache & cache,
                        size_t layer, const AttentionBatch & batch) {
    const int64_t dim = qkv->ne[0] / 3, heads = cache.heads, width = dim / heads, n = qkv->ne[1];
    auto part = [&](int index) {
        return ggml_view_3d(ctx, qkv, width, heads, n, size_t(width) * sizeof(float),
                            qkv->nb[1], size_t(index * dim) * sizeof(float));
    };
    auto * q = part(0);
    auto * k = part(1);
    if (batch.rope_pos) {
        q = ggml_rope(ctx, q, batch.rope_pos, int(width), 0);
        k = ggml_rope(ctx, k, batch.rope_pos, int(width), 0);
    }
    auto update = [&](ggml_tensor * store, ggml_tensor * src) {
        auto * flat = ggml_reshape_2d(ctx, store, dim, cache.capacity * store->ne[3]);
        auto * data = ggml_view_2d(ctx, src, dim, n, src->nb[2], 0);
        auto * updated = ggml_set_rows(ctx, flat, data, batch.writes);
        // The usual slot order needs no copy. Gather only the active prefix
        // when the scheduler reorders slots or leaves gaps.
        if (batch.reads) {
            return ggml_reshape_4d(ctx, ggml_get_rows(ctx, updated, batch.reads), width, heads, batch.length, n);
        }
        return ggml_view_4d(ctx, updated, width, heads, batch.length, n, store->nb[1], store->nb[2],
                            store->nb[3], size_t(batch.first_slot) * store->nb[3]);
    };
    auto * keys = update(cache.k[layer], k);
    auto * values = update(cache.v[layer], part(2));
    auto * queries = ggml_view_4d(ctx, q, width, 1, heads, n, q->nb[1], q->nb[1], q->nb[2], 0);
    auto * scores = ggml_mul_mat(ctx, ggml_permute(ctx, keys, 0, 2, 1, 3), queries);
    if (batch.mask) scores = ggml_add(ctx, scores, batch.mask);
    auto * probs = ggml_soft_max(ctx, ggml_scale(ctx, scores, 1.0f / std::sqrt(float(width))));
    auto * vt = ggml_cont(ctx, ggml_permute(ctx, values, 1, 2, 0, 3));
    return ggml_reshape_2d(ctx, ggml_mul_mat(ctx, vt, probs), dim, n);
}

ggml_tensor * GraphInputs::i32(ggml_context * ctx, std::vector<int32_t> values) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(values.size()));
    ggml_set_input(t);
    i32_.push_back({t, std::move(values)});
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
