// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// Moshi's language model (moshi/models/lm.py), one step per 12.5 Hz frame: the
// Temporal Transformer reads the summed embeddings of the text token and every audio
// codebook and predicts the text token; the DepFormer then predicts the generated
// audio codebooks one after the other, each from the Temporal hidden state and the
// token before it. The hidden vectors and sampled IDs stay in one graph
// until all codebooks of every row are ready.

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "layers/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

namespace vwedjat::moshi_s2s_streaming {

namespace {

constexpr float kRmsEps = 1e-8f;

std::vector<LayerWeights> declare_layers(ModelLoader & ml, const std::string & prefix, uint32_t n, int64_t dim, int64_t ffn) {
    std::vector<LayerWeights> layers;
    for (uint32_t i = 0; i < n; ++i) {
        const std::string b = prefix + "transformer.layers." + std::to_string(i) + ".";
        LayerWeights l;
        l.norm1    = ml.require(b + "norm1.alpha", {dim});
        l.in_proj  = ml.require(b + "self_attn.in_proj_weight", {dim, 3 * dim});
        l.out_proj = ml.require(b + "self_attn.out_proj.weight", {dim, dim});
        l.norm2    = ml.require(b + "norm2.alpha", {dim});
        l.ff_in    = ml.require(b + "gating.linear_in.weight", {dim, 2 * ffn});
        l.ff_out   = ml.require(b + "gating.linear_out.weight", {ffn, dim});
        layers.push_back(l);
    }
    return layers;
}

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * alpha) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, kRmsEps), alpha);
}

// rows first .. first + n of a matrix: the whole matrix when it has just those
ggml_tensor * rows(ggml_context * ctx, ggml_tensor * w, int64_t first, int64_t n) {
    if (first == 0 && w->ne[1] == n) return w;
    return ggml_view_2d(ctx, w, w->ne[0], n, w->nb[1], size_t(first) * w->nb[1]);
}

// A norm scale of kyutai's checkpoint (BF16 there), as F32 like the GGUF's.
ggml_tensor * f32_norm(ModelLoader & ml, const std::string & name, int64_t dim) {
    return ml.computed(name + ".f32", {dim}, ml.read_host(name, {dim}));
}

// Kyutai's layout: the Temporal Transformer as the GGUF names it; the DepFormer's input
// and output matrices under their own names, and its layers shared by the steps, with
// the attention of every step packed into one matrix and a gated feed-forward per step.
LmWeights declare_kyutai(ModelLoader & ml, const Params & p) {
    const int64_t dim = p.dim, dep = p.dep_dim;
    LmWeights w;
    w.text_emb    = ml.require("text_emb.weight", {dim, int64_t(p.text_card) + 1});
    w.text_linear = ml.require("text_linear.weight", {dim, p.text_card});
    w.out_norm    = f32_norm(ml, "out_norm.alpha", dim);
    for (uint32_t i = 0; i < p.n_q; ++i) {
        w.emb.push_back(ml.require("emb." + std::to_string(i) + ".weight", {dim, int64_t(p.card) + 1}));
    }
    for (uint32_t i = 0; i < p.n_layers; ++i) {
        const std::string b = "transformer.layers." + std::to_string(i) + ".";
        LayerWeights l;
        l.norm1    = f32_norm(ml, b + "norm1.alpha", dim);
        l.in_proj  = ml.require(b + "self_attn.in_proj_weight", {dim, 3 * dim});
        l.out_proj = ml.require(b + "self_attn.out_proj.weight", {dim, dim});
        l.norm2    = f32_norm(ml, b + "norm2.alpha", dim);
        l.ff_in    = ml.require(b + "gating.linear_in.weight", {dim, 2 * int64_t(p.ffn_dim)});
        l.ff_out   = ml.require(b + "gating.linear_out.weight", {p.ffn_dim, dim});
        w.layers.push_back(l);
    }
    std::vector<LayerWeights> shared; // norms and packed attention, per DepFormer layer
    for (uint32_t j = 0; j < p.dep_layers; ++j) {
        const std::string b = "depformer.layers." + std::to_string(j) + ".";
        LayerWeights l;
        l.norm1    = f32_norm(ml, b + "norm1.alpha", dep);
        l.in_proj  = ml.require(b + "self_attn.in_proj_weight", {dep, int64_t(p.dep_q) * 3 * dep});
        l.out_proj = ml.require(b + "self_attn.out_proj.weight", {dep, int64_t(p.dep_q) * dep});
        l.norm2    = f32_norm(ml, b + "norm2.alpha", dep);
        shared.push_back(l);
    }
    for (uint32_t i = 0; i < p.dep_q; ++i) {
        const std::string n = std::to_string(i);
        LmWeights::Step s;
        s.linear_in  = ml.require("depformer_in." + n + ".weight", {dim, dep});
        s.linear_out = ml.require("linears." + n + ".weight", {dep, p.card});
        s.emb = i == 0 ? ml.require("depformer_text_emb.weight", {dep, int64_t(p.text_card) + 1})
                       : ml.require("depformer_emb." + std::to_string(i - 1) + ".weight", {dep, int64_t(p.card) + 1});
        for (uint32_t j = 0; j < p.dep_layers; ++j) {
            const std::string b = "depformer.layers." + std::to_string(j) + ".gating." + n + ".";
            LayerWeights l = shared[j];
            l.in_row  = int64_t(i) * 3 * dep;
            l.out_row = int64_t(i) * dep;
            l.ff_in   = ml.require(b + "linear_in.weight", {dep, 2 * int64_t(p.dep_ffn_dim)});
            l.ff_out  = ml.require(b + "linear_out.weight", {p.dep_ffn_dim, dep});
            s.layers.push_back(l);
        }
        w.steps.push_back(std::move(s));
    }
    return w;
}

} // namespace

int32_t pick_token(const float * logits, int n, float temp, int top_k, std::mt19937_64 * rng) {
    if (n <= 0) throw std::logic_error("moshi-s2s-streaming: pick_token over no logits");
    if (!rng || temp <= 0.0f || top_k < 2) return int32_t(std::max_element(logits, logits + n) - logits);
    const int k = std::min(top_k, n);
    std::vector<int32_t> ids(static_cast<size_t>(n));
    std::iota(ids.begin(), ids.end(), 0);
    // ties go to the lower id, so the draw does not depend on the sort
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [logits](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    std::vector<double> w(static_cast<size_t>(k));
    double sum = 0;
    for (int j = 0; j < k; ++j) sum += w[size_t(j)] = std::exp(double(logits[ids[size_t(j)]] - logits[ids[0]]) / temp);
    // 53 random bits: the same draw on every standard library
    double u = double((*rng)() >> 11) * 0x1.0p-53 * sum;
    for (int j = 0; j < k - 1; ++j) {
        if ((u -= w[size_t(j)]) < 0) return ids[size_t(j)];
    }
    return ids[size_t(k - 1)];
}

LmWeights LmWeights::declare(ModelLoader & ml, const Params & p) {
    if (ml.format() == Format::Safetensors) return declare_kyutai(ml, p);
    const int64_t dim = p.dim, dep = p.dep_dim;
    LmWeights w;
    w.text_emb    = ml.require("text_emb.weight", {dim, int64_t(p.text_card) + 1});
    w.text_linear = ml.require("text_linear.weight", {dim, p.text_card});
    w.out_norm    = ml.require("out_norm.alpha", {dim});
    for (uint32_t i = 0; i < p.n_q; ++i) {
        w.emb.push_back(ml.require("emb." + std::to_string(i) + ".weight", {dim, int64_t(p.card) + 1}));
    }
    w.layers = declare_layers(ml, "", p.n_layers, dim, p.ffn_dim);
    for (uint32_t i = 0; i < p.dep_q; ++i) {
        const std::string b = "depformer." + std::to_string(i) + ".";
        Step s;
        s.linear_in  = ml.require(b + "linear_in.weight", {dim, dep});
        s.linear_out = ml.require(b + "linear_out.weight", {dep, p.card});
        s.emb        = ml.require(b + "emb.weight", {dep, int64_t(i == 0 ? p.text_card : p.card) + 1});
        s.layers     = declare_layers(ml, b, p.dep_layers, dep, p.dep_ffn_dim);
        w.steps.push_back(std::move(s));
    }
    return w;
}

Lm::Lm(const Shared & s, GraphRunner & gr, int max_slots)
    : s_(s), sampling_(s.sampling), gr_(gr), max_slots_(max_slots), state_(2 * (size_t(s.p.n_layers) + s.p.dep_layers)) {
    const Params & p = s.p;
    main_  = KvCache::create(state_.ctx(), int(p.n_layers), p.dim, int(p.n_heads), int(p.context), max_slots);
    // positions 0 .. dep_q - 1 of one frame
    depth_ = KvCache::create(state_.ctx(), int(p.dep_layers), p.dep_dim, int(p.dep_heads), int(p.dep_q), max_slots);
    state_.allocate(gr.device(), "the LM caches (" + std::to_string(p.kv_bytes() >> 20) + " MiB per slot)");
}

ggml_tensor * Lm::transformer(ggml_context * ctx, ggml_tensor * x, const std::vector<LayerWeights> & layers,
                              const KvCache & cache, const AttentionBatch & batch) const {
    for (size_t i = 0; i < layers.size(); ++i) {
        const LayerWeights & l = layers[i];
        const int64_t dim  = x->ne[0];
        ggml_tensor * qkv  = ggml_mul_mat(ctx, rows(ctx, l.in_proj, l.in_row, 3 * dim), rms_norm(ctx, x, l.norm1));
        ggml_tensor * attn = attention(ctx, qkv, cache, i, batch);
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, rows(ctx, l.out_proj, l.out_row, dim), attn));
        ggml_tensor * gate = ggml_mul_mat(ctx, l.ff_in, rms_norm(ctx, x, l.norm2));
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, l.ff_out, ggml_swiglu(ctx, gate)));
    }
    return x;
}

namespace {

// Each CPU worker owns disjoint streams and their double-precision draws.
struct HeadSampler {
    float temperature;
    int top_k;
    bool greedy;
    const std::vector<Lm::Input> & batch;

    static void draw_cpu(ggml_tensor * dst, int ith, int nth, void * data) {
        const auto & sampler = *static_cast<HeadSampler *>(data);
        auto * logits = dst->src[0];
        const int n = int(logits->ne[0]);
        for (size_t b = ith; b < sampler.batch.size(); b += nth) {
            auto * rng = sampler.greedy ? nullptr : sampler.batch[b].rng;
            static_cast<int32_t *>(dst->data)[b] =
                pick_token(ggml_get_data_f32(logits) + b * n, n, sampler.temperature, sampler.top_k, rng);
        }
    }
};

} // namespace

std::vector<int32_t> Lm::step(int slot, int64_t position, const std::vector<int32_t> & tokens, std::mt19937_64 & rng) {
    return step_batch({{{slot, position}, tokens, &rng}}).front();
}

std::vector<std::vector<int32_t>> Lm::step_batch(const std::vector<Input> & batch) {
    if (batch.empty()) return {};
    const auto & p = s_.p;
    const auto & w = s_.lm;
    const int64_t n = int64_t(batch.size());
    std::vector<bool> used(max_slots_, false);
    std::vector<Row> rows;
    for (const auto & item : batch) {
        const int slot = item.row.slot;
        if (slot < 0 || slot >= max_slots_ || used[slot] || item.row.position < 0 || !item.rng) {
            throw std::logic_error("invalid or duplicate Moshi LM slot " + std::to_string(slot));
        }
        used[slot] = true;
        if (int(item.tokens.size()) != p.n_inputs()) throw std::logic_error("invalid Moshi LM frame size");
        for (size_t i = 0; i < item.tokens.size(); ++i) {
            if (item.tokens[i] < 0 || uint32_t(item.tokens[i]) > (i ? p.card : p.text_card)) {
                throw std::runtime_error("Moshi LM token outside vocabulary: " + std::to_string(item.tokens[i]));
            }
        }
        rows.push_back(item.row);
    }

    metrics::Span span("moshi_lm");
    std::optional<metrics::Span> phase;
    phase.emplace("build");
    auto * ctx = gr_.begin();
    GraphInputs in;
    auto column = [&](size_t index) {
        std::vector<int32_t> ids;
        for (const auto & item : batch) ids.push_back(item.tokens[index]);
        return in.i32(ctx, std::move(ids));
    };
    HeadSampler text{sampling_.temp_text, sampling_.top_k_text, sampling_.greedy, batch};
    HeadSampler audio{sampling_.temp_audio, sampling_.top_k_audio, sampling_.greedy, batch};
    const bool cpu = ggml_backend_dev_type(gr_.device()) == GGML_BACKEND_DEVICE_TYPE_CPU;
    auto stochastic = [](const HeadSampler & head) {
        return !head.greedy && head.temperature > 0 && head.top_k >= 2;
    };
    // One upload in head-major order preserves the draw sequence of each slot.
    ggml_tensor * draws = nullptr;
    if (!cpu) {
        std::vector<float> values;
        for (int i = 0; i < p.n_outputs(); ++i) {
            if (!stochastic(i ? audio : text)) continue;
            for (const auto & item : batch) values.push_back(float((*item.rng)() >> 40) * 0x1.0p-24f);
        }
        if (!values.empty()) draws = in.f32(ctx, std::move(values));
    }
    size_t next = 0;
    auto sample = [&](ggml_tensor * logits, HeadSampler & head) {
        if (cpu) {
            return ggml_custom_4d(ctx, GGML_TYPE_I32, n, 1, 1, 1, &logits, 1, HeadSampler::draw_cpu, int(n), &head);
        }
        if (!stochastic(head)) return ggml_argmax(ctx, logits);
        auto * u = ggml_view_2d(ctx, draws, 1, n, sizeof(float), next * sizeof(float));
        next += batch.size();
        return sample_token(ctx, logits, u, head.temperature, head.top_k);
    };

    // Preserve the embedding sum order even when the batch changes.
    ggml_tensor * x = nullptr;
    for (uint32_t i = 0; i < p.n_q; ++i) {
        auto * e = ggml_get_rows(ctx, w.emb[i], column(1 + i));
        x = x ? ggml_add(ctx, x, e) : e;
    }
    x = ggml_add(ctx, x, ggml_get_rows(ctx, w.text_emb, column(0)));
    x = transformer(ctx, x, w.layers, main_, AttentionBatch(ctx, in, main_, rows, /*rope=*/true));
    x = rms_norm(ctx, x, w.out_norm);
    auto * token = sample(ggml_mul_mat(ctx, w.text_linear, x), text);
    auto * frame = ggml_reshape_2d(ctx, token, 1, n);
    // Depth history belongs to a batch row for this frame only.
    for (uint32_t i = 0; i < p.dep_q; ++i) {
        const auto & step = w.steps[i];
        for (size_t b = 0; b < rows.size(); ++b) rows[b] = {int(b), i};
        auto * h = ggml_add(ctx, ggml_mul_mat(ctx, step.linear_in, x), ggml_get_rows(ctx, step.emb, token));
        h = transformer(ctx, h, step.layers, depth_, AttentionBatch(ctx, in, depth_, rows, /*rope=*/false));
        token = sample(ggml_mul_mat(ctx, step.linear_out, h), audio);
        frame = ggml_concat(ctx, frame, ggml_reshape_2d(ctx, token, 1, n), 0);
    }
    ggml_set_output(frame);
    auto * gf = gr_.graph(frame);
    phase.emplace("alloc");
    gr_.alloc(gf);
    phase.emplace("upload");
    in.upload();
    phase.emplace("compute");
    gr_.compute(gf);
    phase.emplace("read");
    std::vector<int32_t> data(size_t(ggml_nelements(frame)));
    ggml_backend_tensor_get(frame, data.data(), 0, ggml_nbytes(frame));
    std::vector<std::vector<int32_t>> out;
    const int width = p.n_outputs();
    for (auto it = data.begin(); it != data.end(); it += width) out.emplace_back(it, it + width);
    return out;
}

} // namespace vwedjat::moshi_s2s_streaming
