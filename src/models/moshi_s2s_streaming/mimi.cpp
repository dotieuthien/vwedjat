// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// The Mimi codec (moshi/models/compression.py), one 80 ms frame per call. The
// encoder runs SEANet down to 25 Hz, a causal transformer, a conv down to 12.5 Hz
// and split residual vector quantization (one semantic codebook, seven acoustic
// ones); the decoder runs the same in reverse.
//
// Tensors are [channels, time]: each column is one sample. A causal conv keeps the
// last kernel - stride columns of its input for the next frame and runs as one matrix
// product over overlapping windows, which is why the converter stores conv weights as
// [kernel * in, out]. A transposed conv (kernel = 2 stride) is a matrix product whose
// second half overlaps the next frame's first half.

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace vwedjat::moshi_s2s_streaming {

namespace {

constexpr int kEncoderStrides[] = {4, 5, 6, 8};
constexpr int kDecoderStrides[] = {8, 6, 5, 4};
constexpr float kNormEps = 1e-5f;

std::string at(const char * prefix, int i) { return prefix + std::to_string(i); }

} // namespace

ggml_tensor * MimiWeights::get(const std::string & name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::logic_error("moshi-s2s-streaming: Mimi tensor " + name + " was not declared");
    return it->second;
}

MimiWeights MimiWeights::declare(ModelLoader & ml) {
    using M = MimiParams;
    MimiWeights w;
    auto add = [&](const std::string & name, std::vector<int64_t> shape) {
        ggml_tensor * t = ml.require("mimi." + name, shape);
        if (t->type != GGML_TYPE_F32) {
            throw std::runtime_error(ml.path() + ": tensor mimi." + name + " is " + ggml_type_name(t->type) +
                                     ", Mimi needs F32");
        }
        w.tensors[name] = t;
    };
    auto conv = [&](const std::string & name, int64_t taps, int64_t out, bool bias = true) {
        add(name + ".weight", {taps, out});
        if (bias) add(name + ".bias", {out});
    };
    // a residual block halves the channels with a 3-tap conv and restores them with a 1-tap one
    auto residual = [&](const std::string & name, int64_t ch) {
        conv(name + ".block.1", 3 * ch, ch / 2);
        conv(name + ".block.3", ch / 2, ch);
    };

    const int64_t nf = M::n_filters, top = nf << 4; // 1024 channels after four doublings
    conv("encoder.model.0", 7, nf);
    for (int k = 0; k < 4; ++k) {
        const int64_t ch = nf << k;
        residual(at("encoder.model.", 1 + 3 * k), ch);
        conv(at("encoder.model.", 3 + 3 * k), 2 * kEncoderStrides[k] * ch, 2 * ch);
    }
    conv("encoder.model.14", 3 * top, M::dim);

    conv("decoder.model.0", 7 * M::dim, top);
    for (int k = 0; k < 4; ++k) {
        const int64_t in = top >> k, out = in / 2;
        add(at("decoder.model.", 2 + 3 * k) + ".weight", {in, 2 * kDecoderStrides[k] * out}); // transposed
        add(at("decoder.model.", 2 + 3 * k) + ".bias", {out});
        residual(at("decoder.model.", 3 + 3 * k), out);
    }
    conv("decoder.model.14", 3 * nf, 1);

    for (const char * side : {"encoder.tr.", "decoder.tr."}) {
        for (int i = 0; i < M::n_layers; ++i) {
            const std::string p = at(side, i) + ".";
            add(p + "qkv", {M::dim, 3 * M::dim});
            add(p + "out", {M::dim, M::dim});
            for (const char * n : {"norm1", "norm2"}) {
                add(p + n + ".weight", {M::dim});
                add(p + n + ".bias", {M::dim});
            }
            add(p + "linear1.weight", {M::dim, M::ff_dim});
            add(p + "linear2.weight", {M::ff_dim, M::dim});
            add(p + "layer_scale_1.scale", {M::dim});
            add(p + "layer_scale_2.scale", {M::dim});
        }
    }

    conv("downsample", 4 * M::dim, M::dim, /*bias =*/ false); // 4 taps, stride 2
    add("upsample.weight", {M::dim, 4});                       // depthwise, transposed
    for (const char * q : {"first", "rest"}) {
        add(std::string(q) + ".input_proj.weight", {M::dim, M::codebook_dim});
        add(std::string(q) + ".output_proj.weight", {M::codebook_dim, M::dim});
    }
    for (int i = 0; i < M::n_q; ++i) {
        add(at("book.", i), {M::codebook_dim, M::card});
        add(at("norm.", i), {M::card}); // squared norm of each code, baked in by the converter
    }
    return w;
}

MimiCodec::MimiCodec(const Shared & s, GraphRunner & gr, Side side, int max_slots)
    : s_(s), gr_(gr), side_(side), max_slots_(max_slots), state_(2 * MimiParams::n_layers + 64), pos_(size_t(max_slots), 0) {
    using M = MimiParams;
    kv_ = KvCache::create(state_.ctx(), M::n_layers, M::dim, M::n_heads, M::context, max_slots);

    // Build the graph once without running it, to learn which conv histories it keeps.
    declaring_ = true;
    begin(0);
    if (side_ == Side::Encoder) {
        build_encode();
    } else {
        build_decode(std::vector<int32_t>(M::n_q, 0));
    }
    declaring_ = false;
    for (auto & [name, h] : history_) {
        h.t = ggml_new_tensor_3d(state_.ctx(), GGML_TYPE_F32, h.channels, h.length, max_slots);
    }
    state_.allocate(gr.device(), side_ == Side::Encoder ? "the Mimi encoder state" : "the Mimi decoder state");
}

void MimiCodec::reset_slot(int slot) {
    for (const auto & [name, h] : history_) {
        ggml_backend_tensor_memset(h.t, 0, size_t(slot) * h.t->nb[2], h.t->nb[2]);
    }
    for (const auto * layers : {&kv_.k, &kv_.v}) {
        for (ggml_tensor * t : *layers) ggml_backend_tensor_memset(t, 0, size_t(slot) * t->nb[3], t->nb[3]);
    }
    pos_[size_t(slot)] = 0;
}

void MimiCodec::begin(int slot) {
    if (slot < 0 || slot >= max_slots_) {
        throw std::logic_error("moshi-s2s-streaming: slot " + std::to_string(slot) + " outside Mimi's " +
                               std::to_string(max_slots_) + " slots");
    }
    slot_   = slot;
    pos0_   = declaring_ ? 0 : pos_[size_t(slot)];
    ctx_    = gr_.begin();
    gf_     = ggml_new_graph_custom(ctx_, GraphRunner::kMaxNodes, false);
    inputs_ = GraphInputs{};
    codes_.clear();
}

ggml_tensor * MimiCodec::memory(const std::string & key, int64_t channels, int64_t length) {
    if (declaring_) {
        History & h = history_[key];
        h.channels = channels;
        h.length   = length;
        return ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, channels, length);
    }
    auto it = history_.find(key);
    if (it == history_.end() || it->second.channels != channels || it->second.length != length) {
        throw std::logic_error("moshi-s2s-streaming: Mimi history " + key + " differs from the one declared");
    }
    ggml_tensor * t = it->second.t;
    return ggml_view_2d(ctx_, t, channels, length, t->nb[1], size_t(slot_) * t->nb[2]);
}

ggml_tensor * MimiCodec::conv(ggml_tensor * x, const std::string & name, int stride) {
    ggml_tensor * filter = w(name + ".weight");
    const int64_t channels = x->ne[0], count = x->ne[1] / stride;
    const int64_t pad = filter->ne[0] / channels - stride;
    if (pad) {
        ggml_tensor * past   = memory(name, channels, pad);
        ggml_tensor * prefix = past;
        // Mimi pads the first frame of the downsampling conv by repeating its first
        // sample; the SEANet convs pad with zeros.
        if (name == "downsample" && pos0_ == 0) prefix = ggml_repeat(ctx_, ggml_view_1d(ctx_, x, channels, 0), past);
        x = ggml_concat(ctx_, prefix, x, 1);
        ggml_tensor * tail = ggml_view_1d(ctx_, x, channels * pad, size_t(count * stride) * x->nb[1]);
        ggml_build_forward_expand(gf_, ggml_cpy(ctx_, tail, past));
    }
    ggml_tensor * windows = ggml_view_2d(ctx_, x, filter->ne[0], count, size_t(stride) * x->nb[1], 0);
    ggml_tensor * y = ggml_mul_mat(ctx_, filter, ggml_cont(ctx_, windows));
    return name == "downsample" ? y : ggml_add(ctx_, y, w(name + ".bias"));
}

// The bias is added once, after the overlapping halves are summed.
ggml_tensor * MimiCodec::overlap(ggml_tensor * x, const std::string & name, int stride, int64_t channels) {
    const int64_t block = channels * stride, count = x->ne[1];
    ggml_tensor * past    = memory(name, block, 1);
    ggml_tensor * first   = ggml_cont(ctx_, ggml_view_2d(ctx_, x, block, count, x->nb[1], 0));
    ggml_tensor * second  = ggml_cont(ctx_, ggml_view_2d(ctx_, x, block, count, x->nb[1], size_t(block) * sizeof(float)));
    ggml_tensor * shifted = ggml_concat(ctx_, past, second, 1);
    ggml_tensor * sum     = ggml_add(ctx_, first, ggml_view_2d(ctx_, shifted, block, count, shifted->nb[1], 0));
    ggml_tensor * tail    = ggml_view_1d(ctx_, shifted, block, size_t(count) * shifted->nb[1]);
    ggml_build_forward_expand(gf_, ggml_cpy(ctx_, tail, past));
    ggml_tensor * y = ggml_reshape_2d(ctx_, sum, channels, count * stride);
    return name == "upsample" ? y : ggml_add(ctx_, y, w(name + ".bias"));
}

ggml_tensor * MimiCodec::residual(ggml_tensor * x, const std::string & name) {
    ggml_tensor * h = conv(ggml_elu(ctx_, x), name + ".block.1");
    return ggml_add(ctx_, x, conv(ggml_elu(ctx_, h), name + ".block.3"));
}

// Two causal 25 Hz steps per 12.5 Hz frame.
ggml_tensor * MimiCodec::transform(ggml_tensor * x) {
    using M = MimiParams;
    const char * base   = side_ == Side::Encoder ? "encoder.tr." : "decoder.tr.";
    ggml_tensor * result = nullptr;
    for (int t = 0; t < 2; ++t) {
        const int64_t pos = pos0_ + t;
        ggml_tensor * h     = ggml_view_1d(ctx_, x, M::dim, size_t(t) * x->nb[1]);
        ggml_tensor * index = inputs_.i32(ctx_, int32_t(pos));
        // Mimi stores both keys of the pair before either query. Once the ring wraps, the
        // first query must not see the slot the second key would have overwritten.
        ggml_tensor * mask = nullptr;
        if (t == 0 && pos >= M::context) {
            std::vector<float> m(size_t(M::context), 0.0f);
            m[size_t((pos + 1) % M::context)] = -std::numeric_limits<float>::infinity();
            mask = inputs_.f32(ctx_, std::move(m));
        }
        for (int i = 0; i < M::n_layers; ++i) {
            const std::string p = at(base, i) + ".";
            auto norm = [&](const std::string & n) {
                return ggml_add(ctx_, ggml_mul(ctx_, ggml_norm(ctx_, h, kNormEps), w(p + n + ".weight")), w(p + n + ".bias"));
            };
            ggml_tensor * qkv = ggml_mul_mat(ctx_, w(p + "qkv"), norm("norm1"));
            ggml_tensor * a   = attention(ctx_, gf_, qkv, kv_, size_t(i), slot_, pos, index, mask);
            h = ggml_add(ctx_, h, ggml_mul(ctx_, ggml_mul_mat(ctx_, w(p + "out"), a), w(p + "layer_scale_1.scale")));
            ggml_tensor * ff = ggml_mul_mat(ctx_, w(p + "linear1.weight"), norm("norm2"));
            ff = ggml_mul_mat(ctx_, w(p + "linear2.weight"), ggml_gelu_erf(ctx_, ff));
            h = ggml_add(ctx_, h, ggml_mul(ctx_, ff, w(p + "layer_scale_2.scale")));
        }
        ggml_build_forward_expand(gf_, h); // step 0 before step 1 writes the cache
        result = result ? ggml_concat(ctx_, result, h, 1) : h;
    }
    return result;
}

ggml_tensor * MimiCodec::build_encode() {
    using M = MimiParams;
    ggml_tensor * pcm = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, 1, M::frame_samples);
    ggml_set_input(pcm);
    ggml_tensor * x = conv(pcm, "encoder.model.0");
    int layer = 1;
    for (int stride : kEncoderStrides) {
        x = residual(x, at("encoder.model.", layer));
        x = conv(ggml_elu(ctx_, x), at("encoder.model.", layer + 2), stride);
        layer += 3;
    }
    x = conv(ggml_elu(ctx_, x), "encoder.model.14");
    x = conv(transform(x), "downsample", 2);

    ggml_tensor * residual_vector = nullptr;
    for (int i = 0; i < M::n_q; ++i) {
        // the semantic codebook and the acoustic ones start from projections of their own
        if (i < 2) residual_vector = ggml_mul_mat(ctx_, w(i ? "rest.input_proj.weight" : "first.input_proj.weight"), x);
        ggml_tensor * table = w(at("book.", i));
        ggml_tensor * dot   = ggml_mul_mat(ctx_, table, residual_vector);
        // nearest code: argmax of 2 x.c - |c|^2
        ggml_tensor * id = ggml_argmax(ctx_, ggml_sub(ctx_, ggml_scale(ctx_, dot, 2), w(at("norm.", i))));
        ggml_set_output(id);
        ggml_build_forward_expand(gf_, id);
        codes_.push_back(id);
        if (i > 0 && i + 1 < M::n_q) residual_vector = ggml_sub(ctx_, residual_vector, ggml_get_rows(ctx_, table, id));
    }
    return pcm;
}

ggml_tensor * MimiCodec::build_decode(const std::vector<int32_t> & codes) {
    using M = MimiParams;
    ggml_tensor * semantic = nullptr, * acoustic = nullptr;
    for (int i = 0; i < M::n_q; ++i) {
        ggml_tensor * row = ggml_get_rows(ctx_, w(at("book.", i)), inputs_.i32(ctx_, codes[size_t(i)]));
        if (i == 0) {
            semantic = row;
        } else {
            acoustic = acoustic ? ggml_add(ctx_, acoustic, row) : row;
        }
    }
    ggml_tensor * x = ggml_add(ctx_, ggml_mul_mat(ctx_, w("first.output_proj.weight"), semantic),
                               ggml_mul_mat(ctx_, w("rest.output_proj.weight"), acoustic));
    ggml_tensor * expanded = ggml_mul(ctx_, w("upsample.weight"), x);
    x = overlap(ggml_reshape_2d(ctx_, expanded, 4 * M::dim, 1), "upsample", 2, M::dim);
    x = conv(transform(x), "decoder.model.0");
    int layer = 2;
    for (int stride : kDecoderStrides) {
        const std::string name = at("decoder.model.", layer);
        ggml_tensor * y = ggml_mul_mat(ctx_, w(name + ".weight"), ggml_elu(ctx_, x));
        x = overlap(y, name, stride, x->ne[0] / 2);
        x = residual(x, at("decoder.model.", layer + 1));
        layer += 3;
    }
    x = conv(ggml_elu(ctx_, x), "decoder.model.14");
    ggml_set_output(x);
    ggml_build_forward_expand(gf_, x);
    return x;
}

std::vector<int32_t> MimiCodec::encode(int slot, const float * pcm) {
    metrics::Span span("mimi_encoder");
    if (side_ != Side::Encoder) throw std::logic_error("moshi-s2s-streaming: encode() on the Mimi decoder");
    begin(slot);
    ggml_tensor * in = build_encode();
    gr_.alloc(gf_);
    inputs_.upload();
    ggml_backend_tensor_set(in, pcm, 0, ggml_nbytes(in));
    gr_.compute(gf_);
    pos_[size_t(slot)] += 2;
    std::vector<int32_t> codes;
    for (ggml_tensor * t : codes_) {
        int32_t id = 0;
        ggml_backend_tensor_get(t, &id, 0, sizeof(id));
        codes.push_back(id);
    }
    return codes;
}

void MimiCodec::decode(int slot, const std::vector<int32_t> & codes, float * pcm) {
    metrics::Span span("mimi_decoder");
    using M = MimiParams;
    if (side_ != Side::Decoder) throw std::logic_error("moshi-s2s-streaming: decode() on the Mimi encoder");
    if (codes.size() != size_t(M::n_q)) {
        throw std::runtime_error("moshi-s2s-streaming: Mimi decodes " + std::to_string(M::n_q) + " codes per frame, got " +
                                 std::to_string(codes.size()));
    }
    for (int32_t c : codes) {
        if (c < 0 || c >= M::card) {
            throw std::runtime_error("moshi-s2s-streaming: Mimi code " + std::to_string(c) + " outside 0 .. " +
                                     std::to_string(M::card - 1));
        }
    }
    begin(slot);
    ggml_tensor * out = build_decode(codes);
    gr_.alloc(gf_);
    inputs_.upload();
    gr_.compute(gf_);
    pos_[size_t(slot)] += 2;
    ggml_backend_tensor_get(out, pcm, 0, size_t(M::frame_samples) * sizeof(float));
}

} // namespace vwedjat::moshi_s2s_streaming
