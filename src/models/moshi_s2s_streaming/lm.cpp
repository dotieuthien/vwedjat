// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// Moshi's language model (moshi/models/lm.py), one step per 12.5 Hz frame: the
// Temporal Transformer reads the summed embeddings of the text token and every audio
// codebook and predicts the text token; the DepFormer then predicts the generated
// audio codebooks one after the other, each from the Temporal hidden state and the
// token before it. Greedy: every token is the argmax of its logits.
//
// The two run as separate graphs, so that they can become stages of their own.

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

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

} // namespace

LmWeights LmWeights::declare(ModelLoader & ml, const Params & p) {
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
    : s_(s), gr_(gr), max_slots_(max_slots), state_(2 * (size_t(s.p.n_layers) + s.p.dep_layers)) {
    const Params & p = s.p;
    main_  = KvCache::create(state_.ctx(), int(p.n_layers), p.dim, int(p.n_heads), int(p.context), max_slots);
    // positions 0 .. dep_q - 1 of one frame
    depth_ = KvCache::create(state_.ctx(), int(p.dep_layers), p.dep_dim, int(p.dep_heads), int(p.dep_q), 1);
    state_.allocate(gr.device(), "the LM caches (" + std::to_string(p.kv_bytes() >> 20) + " MiB per slot)");
}

ggml_tensor * Lm::transformer(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x, const std::vector<LayerWeights> & layers,
                              const KvCache & cache, int slot, int64_t offset, ggml_tensor * rope_pos) const {
    for (size_t i = 0; i < layers.size(); ++i) {
        const LayerWeights & l = layers[i];
        ggml_tensor * qkv  = ggml_mul_mat(ctx, l.in_proj, rms_norm(ctx, x, l.norm1));
        ggml_tensor * attn = attention(ctx, gf, qkv, cache, i, slot, offset, rope_pos, nullptr);
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, l.out_proj, attn));
        ggml_tensor * gate = ggml_mul_mat(ctx, l.ff_in, rms_norm(ctx, x, l.norm2));
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, l.ff_out, ggml_swiglu(ctx, gate)));
    }
    return x;
}

int32_t Lm::temporal(int slot, int64_t position, const std::vector<int32_t> & tokens, std::vector<float> & hidden) {
    metrics::Span span("temporal");
    const Params &    p = s_.p;
    const LmWeights & w = s_.lm;
    ggml_context *    ctx = gr_.begin();
    ggml_cgraph *     gf  = ggml_new_graph_custom(ctx, GraphRunner::kMaxNodes, false);
    GraphInputs       in;

    // audio codebooks first, then text: the order of Moshi's sum, which floats keep
    ggml_tensor * x = nullptr;
    for (uint32_t i = 0; i < p.n_q; ++i) {
        ggml_tensor * e = ggml_get_rows(ctx, w.emb[i], in.i32(ctx, tokens[1 + i]));
        x = x ? ggml_add(ctx, x, e) : e;
    }
    x = ggml_add(ctx, x, ggml_get_rows(ctx, w.text_emb, in.i32(ctx, tokens[0])));
    x = transformer(ctx, gf, x, w.layers, main_, slot, position, in.i32(ctx, int32_t(position)));
    x = rms_norm(ctx, x, w.out_norm);
    ggml_set_output(x);
    ggml_tensor * text = ggml_argmax(ctx, ggml_mul_mat(ctx, w.text_linear, x));
    ggml_set_output(text);
    ggml_build_forward_expand(gf, x);
    ggml_build_forward_expand(gf, text);

    gr_.alloc(gf);
    in.upload();
    gr_.compute(gf);
    hidden.resize(size_t(p.dim));
    ggml_backend_tensor_get(x, hidden.data(), 0, ggml_nbytes(x));
    int32_t id = 0;
    ggml_backend_tensor_get(text, &id, 0, sizeof(id));
    return id;
}

std::vector<int32_t> Lm::depformer(const std::vector<float> & hidden, int32_t text) {
    metrics::Span span("depformer");
    const Params &    p = s_.p;
    const LmWeights & w = s_.lm;
    ggml_context *    ctx = gr_.begin();
    ggml_cgraph *     gf  = ggml_new_graph_custom(ctx, GraphRunner::kMaxNodes, false);
    GraphInputs       in;

    ggml_tensor *              x    = in.f32(ctx, hidden);
    ggml_tensor *              prev = in.i32(ctx, text);
    std::vector<ggml_tensor *> ids;
    for (uint32_t i = 0; i < p.dep_q; ++i) {
        const LmWeights::Step & s = w.steps[i];
        ggml_tensor * h = ggml_mul_mat(ctx, s.linear_in, x);
        h = ggml_add(ctx, h, ggml_get_rows(ctx, s.emb, prev));
        h = transformer(ctx, gf, h, s.layers, depth_, 0, i, nullptr);
        prev = ggml_argmax(ctx, ggml_mul_mat(ctx, s.linear_out, h));
        ggml_set_output(prev);
        ggml_build_forward_expand(gf, prev);
        ids.push_back(prev);
    }

    gr_.alloc(gf);
    in.upload();
    gr_.compute(gf);
    std::vector<int32_t> out;
    for (ggml_tensor * t : ids) {
        int32_t id = 0;
        ggml_backend_tensor_get(t, &id, 0, sizeof(id));
        out.push_back(id);
    }
    return out;
}

std::vector<int32_t> Lm::step(int slot, int64_t position, const std::vector<int32_t> & tokens) {
    const Params & p = s_.p;
    if (slot < 0 || slot >= max_slots_) {
        throw std::logic_error("moshi-s2s-streaming: slot " + std::to_string(slot) + " outside the LM's " +
                               std::to_string(max_slots_) + " slots");
    }
    if (int(tokens.size()) != p.n_inputs()) {
        throw std::logic_error("moshi-s2s-streaming: the LM takes " + std::to_string(p.n_inputs()) + " tokens per step, got " +
                               std::to_string(tokens.size()));
    }
    std::vector<float> hidden;
    std::vector<int32_t> out{temporal(slot, position, tokens, hidden)};
    for (int32_t id : depformer(hidden, out[0])) out.push_back(id);
    return out;
}

} // namespace vwedjat::moshi_s2s_streaming
