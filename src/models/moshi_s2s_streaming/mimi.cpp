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
// Tensors are [channels, time, batch]. A causal conv keeps the
// last kernel - stride columns of its input for the next frame and runs as one matrix
// product over overlapping windows, which is why the converter stores conv weights as
// [kernel * in, out]. A transposed conv (kernel = 2 stride) is a matrix product whose
// second half overlaps the next frame's first half.

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

namespace vwedjat::moshi_s2s_streaming {

namespace {

constexpr int kEncoderStrides[] = {4, 5, 6, 8};
constexpr int kDecoderStrides[] = {8, 6, 5, 4};
constexpr float kNormEps = 1e-5f;

std::string at(const char * prefix, int i) { return prefix + std::to_string(i); }

std::string shape_str(const std::vector<int64_t> & shape) {
    std::string s = "{";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "}";
}

// How a Mimi weight of kyutai's checkpoint maps onto ours.
enum class Layout {
    kAsIs,     // the same values in the same order
    kConv,     // [out, in, kernel] -> [out, kernel * in]
    kConvTr,   // [in, out, kernel] -> [kernel * out, in]
    kUpsample, // [channels, 1, kernel] -> [kernel, channels]
};

// The values of kyutai's conv weight `theirs` in our layout, of our shape (ggml order).
std::vector<float> relaid(ModelLoader & ml, const std::string & theirs, const std::vector<int64_t> & shape, Layout layout) {
    const TensorInfo * info = ml.find_tensor(theirs);
    if (!info) throw std::runtime_error(ml.path() + ": missing tensor '" + theirs + "'");
    const std::vector<int64_t> & s = info->shape; // ggml order: {kernel, in, out}, {kernel, out, in}, {kernel, 1, ch}
    const int64_t k = s.size() == 3 ? s[0] : 0, a = s.size() == 3 ? s[1] : 0, b = s.size() == 3 ? s[2] : 0;
    const std::vector<int64_t> expected = layout == Layout::kConv   ? std::vector<int64_t>{k * a, b}
                                        : layout == Layout::kConvTr ? std::vector<int64_t>{b, k * a}
                                                                    : std::vector<int64_t>{b, a == 1 ? k : 0};
    if (expected != shape) {
        throw std::runtime_error(ml.path() + ": tensor " + theirs + " of shape " + shape_str(s) + " gives Mimi " +
                                 shape_str(expected) + ", expected " + shape_str(shape));
    }
    const std::vector<float> src = ml.read_host(theirs, s);
    std::vector<float> dst(src.size());
    for (int64_t o = 0; o < b; ++o) {
        for (int64_t c = 0; c < a; ++c) {
            for (int64_t t = 0; t < k; ++t) {
                const float v = src[size_t((o * a + c) * k + t)];
                if (layout == Layout::kConv) {
                    dst[size_t((o * k + t) * a + c)] = v;     // out o, in c, tap t
                } else if (layout == Layout::kConvTr) {
                    dst[size_t((t * a + c) * b + o)] = v;     // in o, out c, tap t
                } else {
                    dst[size_t(t * b + o)] = v;               // channel o, tap t
                }
            }
        }
    }
    return dst;
}

struct Codebook {
    std::vector<float> table; // [card, codebook_dim]
    std::vector<float> norm;  // squared norm of each code
};

// An EMA codebook as inference uses it: the sum of the vectors assigned to each code over
// its usage (EuclideanCodebook.embedding, epsilon 1e-5).
Codebook ema_codebook(ModelLoader & ml, const std::string & prefix) {
    using M = MimiParams;
    Codebook book;
    book.table = ml.read_host(prefix + "embedding_sum", {M::codebook_dim, M::card});
    const std::vector<float> usage = ml.read_host(prefix + "cluster_usage", {M::card});
    book.norm.resize(size_t(M::card));
    for (int64_t i = 0; i < M::card; ++i) {
        const float n = std::max(usage[size_t(i)], 1e-5f);
        double sq = 0;
        for (int64_t d = 0; d < M::codebook_dim; ++d) {
            float & v = book.table[size_t(i * M::codebook_dim + d)];
            v /= n;
            sq += double(v) * v;
        }
        book.norm[size_t(i)] = float(sq);
    }
    return book;
}

} // namespace

ggml_tensor * MimiWeights::get(const std::string & name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::logic_error("moshi-s2s-streaming: Mimi tensor " + name + " was not declared");
    return it->second;
}

MimiWeights MimiWeights::declare(ModelLoader & ml) {
    using M = MimiParams;
    // kyutai's checkpoint: its own names, convs in PyTorch's layout, EMA codebooks
    const bool kyutai = ml.format() == Format::Safetensors;
    MimiWeights w;
    auto add = [&](const std::string & name, std::vector<int64_t> shape, const std::string & theirs, Layout layout) {
        ggml_tensor * t = !kyutai                      ? ml.require("mimi." + name, shape)
                        : layout == Layout::kAsIs ? ml.require(theirs, shape)
                                                       : ml.computed("mimi." + name, shape, relaid(ml, theirs, shape, layout));
        if (t->type != GGML_TYPE_F32) {
            throw std::runtime_error(ml.path() + ": tensor " + (kyutai ? theirs : "mimi." + name) + " is " +
                                     ggml_type_name(t->type) + ", Mimi needs F32");
        }
        w.tensors[name] = t;
    };
    // theirs: kyutai's name without ".weight" (by default name.conv.conv)
    auto conv = [&](const std::string & name, int64_t taps, int64_t out, bool bias = true, std::string theirs = {}) {
        if (theirs.empty()) theirs = name + ".conv.conv";
        add(name + ".weight", {taps, out}, theirs + ".weight", Layout::kConv);
        if (bias) add(name + ".bias", {out}, theirs + ".bias", Layout::kAsIs);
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
        const std::string name = at("decoder.model.", 2 + 3 * k);
        add(name + ".weight", {in, 2 * kDecoderStrides[k] * out}, name + ".convtr.convtr.weight", Layout::kConvTr); // transposed
        add(name + ".bias", {out}, name + ".convtr.convtr.bias", Layout::kAsIs);
        residual(at("decoder.model.", 3 + 3 * k), out);
    }
    conv("decoder.model.14", 3 * nf, 1);

    for (const char * side : {"encoder", "decoder"}) {
        for (int i = 0; i < M::n_layers; ++i) {
            const std::string p = std::string(side) + ".tr." + std::to_string(i) + ".";
            const std::string q = std::string(side) + "_transformer.transformer.layers." + std::to_string(i) + ".";
            add(p + "qkv", {M::dim, 3 * M::dim}, q + "self_attn.in_proj_weight", Layout::kAsIs);
            add(p + "out", {M::dim, M::dim}, q + "self_attn.out_proj.weight", Layout::kAsIs);
            for (const char * n : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "layer_scale_1.scale",
                                   "layer_scale_2.scale"}) {
                add(p + n, {M::dim}, q + n, Layout::kAsIs);
            }
            add(p + "linear1.weight", {M::dim, M::ff_dim}, q + "linear1.weight", Layout::kAsIs);
            add(p + "linear2.weight", {M::ff_dim, M::dim}, q + "linear2.weight", Layout::kAsIs);
        }
    }

    conv("downsample", 4 * M::dim, M::dim, /*bias =*/ false, "downsample.conv.conv.conv"); // 4 taps, stride 2
    add("upsample.weight", {M::dim, 4}, "upsample.convtr.convtr.convtr.weight", Layout::kUpsample); // depthwise, transposed
    for (const char * q : {"first", "rest"}) {
        const std::string theirs = std::string("quantizer.rvq_") + q;
        add(std::string(q) + ".input_proj.weight", {M::dim, M::codebook_dim}, theirs + ".input_proj.weight", Layout::kConv);
        add(std::string(q) + ".output_proj.weight", {M::codebook_dim, M::dim}, theirs + ".output_proj.weight", Layout::kConv);
    }
    for (int i = 0; i < M::n_q; ++i) {
        if (!kyutai) {
            add(at("book.", i), {M::codebook_dim, M::card}, {}, Layout::kAsIs);
            add(at("norm.", i), {M::card}, {}, Layout::kAsIs); // squared norm of each code, baked in by the converter
            continue;
        }
        const std::string vq = i == 0 ? "quantizer.rvq_first.vq.layers.0." : "quantizer.rvq_rest.vq.layers." + std::to_string(i - 1) + ".";
        const Codebook book = ema_codebook(ml, vq + "_codebook.");
        w.tensors[at("book.", i)] = ml.computed("mimi." + at("book.", i), {M::codebook_dim, M::card}, book.table);
        w.tensors[at("norm.", i)] = ml.computed("mimi." + at("norm.", i), {M::card}, book.norm);
    }
    if (kyutai) {
        // the codebooks past the eighth, and whether each was initialized in training
        ml.ignore_prefix("quantizer.rvq_first.vq.layers.0._codebook._initialized");
        for (int i = 0; ml.find_tensor("quantizer.rvq_rest.vq.layers." + std::to_string(i) + "._codebook.embedding_sum"); ++i) {
            const std::string layer = "quantizer.rvq_rest.vq.layers." + std::to_string(i) + ".";
            ml.ignore_prefix(i < M::n_q - 1 ? layer + "_codebook._initialized" : layer);
        }
    }
    return w;
}

MimiCodec::MimiCodec(const Shared & s, GraphRunner & gr, Side side, int max_slots)
    : s_(s), gr_(gr), side_(side), max_slots_(max_slots), state_(2 * MimiParams::n_layers + 64), pos_(size_t(max_slots), 0) {
    using M = MimiParams;
    kv_ = KvCache::create(state_.ctx(), M::n_layers, M::dim, M::n_heads, M::context, max_slots);

    // Build the graph once without running it, to learn which conv histories it keeps.
    declaring_ = true;
    begin({0});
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
    if (slot < 0 || slot >= max_slots_) throw std::logic_error("invalid Mimi slot " + std::to_string(slot));
    for (const auto & [name, h] : history_) {
        ggml_backend_tensor_memset(h.t, 0, size_t(slot) * h.t->nb[2], h.t->nb[2]);
    }
    for (const auto * layers : {&kv_.k, &kv_.v}) {
        for (ggml_tensor * t : *layers) ggml_backend_tensor_memset(t, 0, size_t(slot) * t->nb[3], t->nb[3]);
    }
    pos_[size_t(slot)] = 0;
}

void MimiCodec::begin(const std::vector<int> & slots) {
    std::vector<bool> used(max_slots_, false);
    if (slots.empty()) throw std::logic_error("empty Mimi batch");
    for (int slot : slots) {
        if (slot < 0 || slot >= max_slots_ || used[slot]) {
            throw std::logic_error("invalid or duplicate Mimi slot " + std::to_string(slot));
        }
        used[slot] = true;
    }
    slots_ = slots;
    batch_ = int64_t(slots.size());
    ctx_    = gr_.begin();
    gf_     = nullptr;
    order_.clear();
    inputs_ = GraphInputs{};
    codes_.clear();
}

// The graph of what was built, its nodes in the order it was built in: a step's cache
// writes and histories land where the next one reads them.
void MimiCodec::finish_graph() {
    gf_ = gr_.graph(order_.front());
    for (size_t i = 1; i < order_.size(); ++i) ggml_build_forward_expand(gf_, order_[i]);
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
    ggml_tensor * past = nullptr;
    for (int slot : slots_) {
        auto * row = ggml_view_2d(ctx_, t, channels, length, t->nb[1], size_t(slot) * t->nb[2]);
        past = past ? ggml_concat(ctx_, past, row, 2) : row;
    }
    return past;
}

void MimiCodec::save(const std::string & key, ggml_tensor * x, int64_t start) {
    if (declaring_) return;
    auto * store = history_.at(key).t;
    for (size_t b = 0; b < slots_.size(); ++b) {
        auto * tail = ggml_view_1d(ctx_, x, store->ne[0] * store->ne[1], b * x->nb[2] + size_t(start) * x->nb[1]);
        auto * dst = ggml_view_1d(ctx_, store, tail->ne[0], size_t(slots_[b]) * store->nb[2]);
        order_.push_back(ggml_cpy(ctx_, tail, dst));
    }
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
        if (name == "downsample") {
            prefix = nullptr;
            for (size_t b = 0; b < slots_.size(); ++b) {
                auto * row = ggml_view_2d(ctx_, past, channels, pad, past->nb[1], b * past->nb[2]);
                if (declaring_ || pos_[slots_[b]] == 0) {
                    row = ggml_repeat(ctx_, ggml_view_1d(ctx_, x, channels, b * x->nb[2]), row);
                }
                prefix = prefix ? ggml_concat(ctx_, prefix, row, 2) : row;
            }
        }
        x = ggml_concat(ctx_, prefix, x, 1);
        save(name, x, count * stride);
    }
    ggml_tensor * windows = ggml_view_3d(ctx_, x, filter->ne[0], count, batch_, size_t(stride) * x->nb[1], x->nb[2], 0);
    // Tile the time axis of narrowing decoder convolutions so CUDA uses
    // batched GEMM even for one stream and rounds the same way for two.
    auto * packed = ggml_cont(ctx_, windows);
    const bool tile = side_ == Side::Decoder && filter->ne[1] < channels && count % 2 == 0;
    if (tile) packed = ggml_reshape_3d(ctx_, packed, filter->ne[0], count / 2, 2 * batch_);
    auto * y = ggml_mul_mat(ctx_, filter, packed);
    if (tile) y = ggml_reshape_3d(ctx_, y, filter->ne[1], count, batch_);
    return name == "downsample" ? y : ggml_add(ctx_, y, w(name + ".bias"));
}

// The bias is added once, after the overlapping halves are summed.
ggml_tensor * MimiCodec::overlap(ggml_tensor * x, const std::string & name, int stride, int64_t channels) {
    const int64_t block = channels * stride, count = x->ne[1];
    ggml_tensor * past    = memory(name, block, 1);
    ggml_tensor * first   = ggml_cont(ctx_, ggml_view_3d(ctx_, x, block, count, batch_, x->nb[1], x->nb[2], 0));
    ggml_tensor * second  = ggml_cont(ctx_, ggml_view_3d(ctx_, x, block, count, batch_, x->nb[1], x->nb[2], size_t(block) * sizeof(float)));
    ggml_tensor * shifted = ggml_concat(ctx_, past, second, 1);
    ggml_tensor * sum     = ggml_add(ctx_, first, ggml_view_3d(ctx_, shifted, block, count, batch_, shifted->nb[1], shifted->nb[2], 0));
    save(name, shifted, count);
    ggml_tensor * y = ggml_reshape_3d(ctx_, sum, channels, count * stride, batch_);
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
        std::vector<Row> rows;
        for (int slot : slots_) rows.push_back({slot, declaring_ ? t : pos_[slot] + t});
        AttentionBatch batch(ctx_, inputs_, kv_, rows, /*rope=*/true, /*first_of_pair=*/t == 0);
        auto * h = ggml_cont(ctx_, ggml_view_2d(ctx_, x, M::dim, batch_, x->nb[2], size_t(t) * x->nb[1]));
        for (int i = 0; i < M::n_layers; ++i) {
            const std::string p = at(base, i) + ".";
            auto norm = [&](const std::string & n) {
                return ggml_add(ctx_, ggml_mul(ctx_, ggml_norm(ctx_, h, kNormEps), w(p + n + ".weight")), w(p + n + ".bias"));
            };
            ggml_tensor * qkv = ggml_mul_mat(ctx_, w(p + "qkv"), norm("norm1"));
            ggml_tensor * a   = attention(ctx_, qkv, kv_, size_t(i), batch);
            h = ggml_add(ctx_, h, ggml_mul(ctx_, ggml_mul_mat(ctx_, w(p + "out"), a), w(p + "layer_scale_1.scale")));
            ggml_tensor * ff = ggml_mul_mat(ctx_, w(p + "linear1.weight"), norm("norm2"));
            ff = ggml_mul_mat(ctx_, w(p + "linear2.weight"), ggml_gelu_erf(ctx_, ff));
            h = ggml_add(ctx_, h, ggml_mul(ctx_, ff, w(p + "layer_scale_2.scale")));
        }
        order_.push_back(h); // step 0 before step 1 writes the cache
        h = ggml_reshape_3d(ctx_, h, M::dim, 1, batch_);
        result = result ? ggml_concat(ctx_, result, h, 1) : h;
    }
    return result;
}

ggml_tensor * MimiCodec::build_encode() {
    using M = MimiParams;
    ggml_tensor * pcm = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, 1, M::frame_samples, batch_);
    ggml_set_input(pcm);
    ggml_tensor * x = conv(pcm, "encoder.model.0");
    int layer = 1;
    for (int stride : kEncoderStrides) {
        x = residual(x, at("encoder.model.", layer));
        x = conv(ggml_elu(ctx_, x), at("encoder.model.", layer + 2), stride);
        layer += 3;
    }
    x = conv(ggml_elu(ctx_, x), "encoder.model.14");
    x = ggml_reshape_2d(ctx_, conv(transform(x), "downsample", 2), M::dim, batch_);

    ggml_tensor * residual_vector = nullptr;
    for (int i = 0; i < M::n_q; ++i) {
        // the semantic codebook and the acoustic ones start from projections of their own
        if (i < 2) residual_vector = ggml_mul_mat(ctx_, w(i ? "rest.input_proj.weight" : "first.input_proj.weight"), x);
        ggml_tensor * table = w(at("book.", i));
        ggml_tensor * dot   = ggml_mul_mat(ctx_, table, residual_vector);
        // nearest code: argmax of 2 x.c - |c|^2
        ggml_tensor * id = ggml_argmax(ctx_, ggml_sub(ctx_, ggml_scale(ctx_, dot, 2), w(at("norm.", i))));
        ggml_set_output(id);
        order_.push_back(id);
        codes_.push_back(id);
        if (i > 0 && i + 1 < M::n_q) residual_vector = ggml_sub(ctx_, residual_vector, ggml_get_rows(ctx_, table, id));
    }
    return pcm;
}

ggml_tensor * MimiCodec::build_decode(const std::vector<int32_t> & codes) {
    using M = MimiParams;
    ggml_tensor * semantic = nullptr, * acoustic = nullptr;
    for (int i = 0; i < M::n_q; ++i) {
        std::vector<int32_t> ids;
        for (size_t b = 0; b < slots_.size(); ++b) ids.push_back(codes[b * M::n_q + i]);
        auto * row = ggml_get_rows(ctx_, w(at("book.", i)), inputs_.i32(ctx_, std::move(ids)));
        if (i == 0) {
            semantic = row;
        } else {
            acoustic = acoustic ? ggml_add(ctx_, acoustic, row) : row;
        }
    }
    ggml_tensor * x = ggml_add(ctx_, ggml_mul_mat(ctx_, w("first.output_proj.weight"), semantic),
                               ggml_mul_mat(ctx_, w("rest.output_proj.weight"), acoustic));
    auto * filter = ggml_repeat_4d(ctx_, w("upsample.weight"), M::dim, 4, batch_, 1);
    auto * expanded = ggml_mul(ctx_, filter, ggml_reshape_3d(ctx_, x, M::dim, 1, batch_));
    x = overlap(ggml_reshape_3d(ctx_, expanded, 4 * M::dim, 1, batch_), "upsample", 2, M::dim);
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
    order_.push_back(x);
    return x;
}

std::vector<int32_t> MimiCodec::encode(const std::vector<int> & slots, const float * pcm) {
    metrics::Span span("mimi_encoder");
    if (side_ != Side::Encoder) throw std::logic_error("moshi-s2s-streaming: encode() on the Mimi decoder");
    std::optional<metrics::Span> phase; // as in Lm::step
    phase.emplace("build");
    begin(slots);
    ggml_tensor * in = build_encode();
    finish_graph();
    phase.emplace("alloc");
    gr_.alloc(gf_);
    phase.emplace("upload");
    inputs_.upload();
    ggml_backend_tensor_set(in, pcm, 0, ggml_nbytes(in));
    phase.emplace("compute");
    gr_.compute(gf_);
    for (int slot : slots) pos_[slot] += 2;
    phase.emplace("read");
    std::vector<int32_t> codes(slots.size() * MimiParams::n_q), ids(slots.size());
    for (size_t i = 0; i < codes_.size(); ++i) {
        ggml_backend_tensor_get(codes_[i], ids.data(), 0, ggml_nbytes(codes_[i]));
        for (size_t b = 0; b < slots.size(); ++b) codes[b * MimiParams::n_q + i] = ids[b];
    }
    return codes;
}

void MimiCodec::decode(const std::vector<int> & slots, const std::vector<int32_t> & codes, float * pcm) {
    metrics::Span span("mimi_decoder");
    using M = MimiParams;
    if (side_ != Side::Decoder) throw std::logic_error("moshi-s2s-streaming: decode() on the Mimi encoder");
    if (codes.size() != slots.size() * M::n_q) {
        throw std::runtime_error("moshi-s2s-streaming: Mimi decodes " + std::to_string(M::n_q) + " codes per frame, got " +
                                 std::to_string(codes.size()));
    }
    for (int32_t c : codes) {
        if (c < 0 || c >= M::card) {
            throw std::runtime_error("moshi-s2s-streaming: Mimi code " + std::to_string(c) + " outside 0 .. " +
                                     std::to_string(M::card - 1));
        }
    }
    std::optional<metrics::Span> phase; // as in Lm::step
    phase.emplace("build");
    begin(slots);
    ggml_tensor * out = build_decode(codes);
    finish_graph();
    phase.emplace("alloc");
    gr_.alloc(gf_);
    phase.emplace("upload");
    inputs_.upload();
    phase.emplace("compute");
    gr_.compute(gf_);
    for (int slot : slots) pos_[slot] += 2;
    phase.emplace("read");
    ggml_backend_tensor_get(out, pcm, 0, ggml_nbytes(out));
}

} // namespace vwedjat::moshi_s2s_streaming
