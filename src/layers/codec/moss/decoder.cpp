// Copyright 2026 OpenMOSS and the HuggingFace Inc. team.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.

#include "layers/codec/moss/decoder.hpp"

#include <vwedjat/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vwedjat::layers {
namespace {

const char * const kWhat = "MOSS audio tokenizer";

std::runtime_error bad(const ModelLoader & ml, const std::string & why) {
    return std::runtime_error(std::string(kWhat) + ": " + ml.path() + ": " + why);
}

// A copy into a cache is a root of the graph, added before the nodes that read the cache:
// ggml computes the nodes in the order they were added.
void add_root(GraphRunner & gr, ggml_cgraph *& gf, ggml_tensor * t) {
    if (!gf) gf = gr.graph(t);
    else     ggml_build_forward_expand(gf, t);
}

ggml_tensor * layer_norm(ggml_context * c, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w), b);
}

// One token becomes `patch` tokens: (d * patch, T) -> (d, T * patch). A token's vector is
// d rows of `patch` values, and token j of its patch takes value j of every row.
ggml_tensor * unpatch(ggml_context * c, ggml_tensor * x, int64_t patch) {
    const int64_t d = x->ne[0] / patch, T = x->ne[1];
    x = ggml_reshape_3d(c, x, patch, d, T);
    x = ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3)); // (d, patch, T)
    return ggml_reshape_2d(c, x, d, patch * T);
}

// rows [first, first + n) of a (rows, T) tensor, contiguous
ggml_tensor * rows(ggml_context * c, ggml_tensor * x, int64_t first, int64_t n) {
    return ggml_cont(c, ggml_view_2d(c, x, n, x->ne[1], x->nb[1], size_t(first) * x->nb[0]));
}

} // namespace

//
// hparams
//

uint32_t MossCodecParams::tokens_per_frame(size_t s) const {
    uint32_t n = first_patch;
    for (size_t i = 0; i < s; ++i) n *= stages[i].patch;
    return n;
}

MossCodecParams MossCodecParams::load(const ModelLoader & ml, const std::string & prefix, uint32_t n_codebooks) {
    const std::string base = prefix + "codec.";
    auto u32 = [&](const std::string & name) {
        const std::string key = base + name;
        return ml.get_u32(Key{key.c_str(), nullptr});
    };
    auto f32 = [&](const std::string & name) {
        const std::string key = base + name;
        return ml.get_f32(Key{key.c_str(), nullptr});
    };

    MossCodecParams p;
    p.n_codebooks       = n_codebooks;
    p.sample_rate       = u32("sample_rate");
    p.samples_per_frame = u32("frame_length");
    p.channels          = u32("channel_count");
    p.code_dim          = u32("code_dim");
    p.rvq_dim           = u32("rvq_dim");
    p.codebook_dim      = u32("codebook_dim");
    p.codebook_size     = u32("codebook_size");
    p.first_patch       = u32("patch");
    const std::string quantizer_key = base + "quantizer";
    const std::string quantizer     = ml.get_str(Key{quantizer_key.c_str(), nullptr});
    if (quantizer != "rlfq") throw bad(ml, "quantizer '" + quantizer + "', not rlfq");

    const uint32_t n_stages = u32("stage_count");
    if (n_stages == 0) throw bad(ml, "the decoder has no transformer stage");
    if (p.sample_rate == 0 || p.samples_per_frame == 0 || p.channels == 0 || p.first_patch == 0) throw bad(ml, "invalid hparams");

    double rate = double(p.sample_rate) / p.samples_per_frame * p.first_patch; // tokens a second
    for (uint32_t s = 0; s < n_stages; ++s) {
        const std::string st = "stage." + std::to_string(s) + ".";
        Stage stage;
        stage.input_dim  = u32(st + "input_length");
        stage.output_dim = u32(st + "output_length");
        stage.n_layers   = u32(st + "block_count");
        stage.patch      = u32(st + "patch");
        stage.context    = uint32_t(std::lround(rate * double(f32(st + "context_seconds"))));
        stage.rope_base  = f32(st + "rope.freq_base");
        stage.norm_eps   = f32(st + "attention.layer_norm_epsilon");
        const uint32_t d = u32(st + "embedding_length"), ff = u32(st + "feed_forward_length"), h = u32(st + "attention.head_count");
        if (s > 0 && (d != p.d_model || ff != p.d_ff || h != p.n_heads)) {
            throw bad(ml, "stage " + std::to_string(s) + " has another width, feed-forward or head count than stage 0");
        }
        p.d_model = d;
        p.d_ff    = ff;
        p.n_heads = h;
        if (stage.patch == 0 || stage.context == 0 || stage.n_layers == 0 || stage.output_dim % stage.patch != 0) {
            throw bad(ml, "stage " + std::to_string(s) + ": invalid hparams");
        }
        if (!(stage.rope_base > 1.0f) || !(stage.norm_eps > 0.0f)) {
            throw bad(ml, "stage " + std::to_string(s) + ": rope.freq_base " + std::to_string(stage.rope_base) +
                              ", attention.layer_norm_epsilon " + std::to_string(stage.norm_eps));
        }
        p.stages.push_back(stage);
        rate *= stage.patch;
    }
    if (p.n_heads == 0 || p.d_model % p.n_heads != 0 || (p.d_model / p.n_heads) % 2 != 0) {
        throw bad(ml, "d_model " + std::to_string(p.d_model) + " with " + std::to_string(p.n_heads) + " heads");
    }

    // what the stages must fit together to: the frames' vectors in, interleaved samples out
    if (p.code_dim % p.first_patch != 0 || p.stages.front().input_dim != p.code_dim / p.first_patch) {
        throw bad(ml, "stage 0 takes " + std::to_string(p.stages.front().input_dim) + " values, not code_dim " +
                          std::to_string(p.code_dim) + " / patch " + std::to_string(p.first_patch));
    }
    for (uint32_t s = 1; s < n_stages; ++s) {
        const Stage & before = p.stages[s - 1];
        if (p.stages[s].input_dim != before.output_dim / before.patch) {
            throw bad(ml, "stage " + std::to_string(s) + " takes " + std::to_string(p.stages[s].input_dim) + " values, stage " +
                              std::to_string(s - 1) + " gives " + std::to_string(before.output_dim / before.patch));
        }
    }
    const Stage & last = p.stages.back();
    if (last.output_dim != last.patch ||
        uint64_t(p.tokens_per_frame(n_stages - 1)) * last.patch != uint64_t(p.samples_per_frame) * p.channels) {
        throw bad(ml, "the stages give " + std::to_string(uint64_t(p.tokens_per_frame(n_stages - 1)) * last.patch) +
                          " values a frame, not " + std::to_string(p.samples_per_frame) + " samples of " +
                          std::to_string(p.channels) + " channels");
    }
    return p;
}

//
// weights
//

MossCodecWeights MossCodecWeights::declare(ModelLoader & ml, const MossCodecParams & p) {
    MossCodecWeights w;
    for (uint32_t i = 0; i < p.n_codebooks; ++i) {
        const std::string n = "codec.vq." + std::to_string(i) + ".";
        w.codebook.push_back(ml.require(n + "codebook.weight", {p.codebook_dim, p.codebook_size}));
        w.vq_out_w.push_back(ml.require(n + "out.weight", {p.codebook_dim, p.rvq_dim}));
        w.vq_out_b.push_back(ml.require(n + "out.bias", {p.rvq_dim}));
    }
    w.out_w = ml.require("codec.vq_out.weight", {p.rvq_dim, p.code_dim});
    w.out_b = ml.require("codec.vq_out.bias", {p.code_dim});

    const int64_t D = p.d_model;
    for (size_t s = 0; s < p.stages.size(); ++s) {
        const MossCodecParams::Stage & st = p.stages[s];
        const std::string n = "codec.dec." + std::to_string(s) + ".";
        Stage stage;
        stage.in  = ml.require(n + "in.weight", {st.input_dim, D});
        stage.out = ml.require(n + "out.weight", {D, st.output_dim});
        for (uint32_t l = 0; l < st.n_layers; ++l) {
            const std::string ln = n + "blk." + std::to_string(l) + ".";
            Layer layer;
            layer.attn_norm_w = ml.require(ln + "attn_norm.weight", {D});
            layer.attn_norm_b = ml.require(ln + "attn_norm.bias", {D});
            layer.ffn_norm_w  = ml.require(ln + "ffn_norm.weight", {D});
            layer.ffn_norm_b  = ml.require(ln + "ffn_norm.bias", {D});
            layer.attn_qkv    = ml.require(ln + "attn_qkv.weight", {D, 3 * D});
            layer.attn_output = ml.require(ln + "attn_output.weight", {D, D});
            layer.ffn_up      = ml.require(ln + "ffn_up.weight", {D, p.d_ff});
            layer.ffn_down    = ml.require(ln + "ffn_down.weight", {p.d_ff, D});
            layer.attn_scale  = ml.require(ln + "attn_scale", {D});
            layer.ffn_scale   = ml.require(ln + "ffn_scale", {D});
            stage.layers.push_back(layer);
        }
        w.stages.push_back(std::move(stage));
    }
    return w;
}

//
// decoder
//

MossCodecDecoder::MossCodecDecoder(const MossCodecParams & p, const MossCodecWeights & w, GraphRunner & gr, int max_slots,
                                   int max_chunk_frames)
    : p_(p), w_(w), gr_(gr), slots_(size_t(max_slots)), max_chunk_frames_(max_chunk_frames) {
    if (max_chunk_frames < 1) throw std::logic_error(std::string(kWhat) + ": chunks of " + std::to_string(max_chunk_frames) + " frames");
}

MossCodecDecoder::~MossCodecDecoder() {
    for (Slot & st : slots_) {
        if (st.buf) ggml_backend_buffer_free(st.buf);
        if (st.ctx) ggml_free(st.ctx);
    }
}

// The ring of a stage holds what the first token of the largest chunk still attends to
// (context - 1 positions before it) and the chunk itself: a chunk's own tokens then never
// replace a position one of them needs.
uint32_t MossCodecDecoder::ring(size_t stage) const {
    return p_.stages[stage].context - 1 + uint32_t(max_chunk_frames_) * p_.tokens_per_frame(stage);
}

MossCodecDecoder::Slot & MossCodecDecoder::slot_state(int slot) {
    if (slot < 0 || size_t(slot) >= slots_.size()) {
        throw std::logic_error(std::string(kWhat) + ": slot " + std::to_string(slot) + " of " + std::to_string(slots_.size()));
    }
    Slot & st = slots_[size_t(slot)];
    if (st.ctx) return st;

    size_t n_layers = 0;
    for (const auto & stage : p_.stages) n_layers += stage.n_layers;
    ggml_init_params params = {ggml_tensor_overhead() * 2 * n_layers, nullptr, /*no_alloc =*/ true};
    st.ctx = ggml_init(params);
    for (size_t s = 0; s < p_.stages.size(); ++s) {
        st.k.emplace_back();
        st.v.emplace_back();
        for (uint32_t l = 0; l < p_.stages[s].n_layers; ++l) {
            st.k.back().push_back(ggml_new_tensor_1d(st.ctx, GGML_TYPE_F32, int64_t(p_.d_model) * ring(s)));
            st.v.back().push_back(ggml_new_tensor_1d(st.ctx, GGML_TYPE_F32, int64_t(p_.d_model) * ring(s)));
        }
    }
    st.buf = ggml_backend_alloc_ctx_tensors_from_buft(st.ctx, ggml_backend_dev_buffer_type(gr_.device()));
    if (!st.buf) {
        ggml_free(st.ctx);
        st = Slot{};
        throw std::runtime_error(std::string(kWhat) + ": cannot allocate the caches of slot " + std::to_string(slot) + " on " +
                                 ggml_backend_dev_name(gr_.device()));
    }
    // An empty place of a ring is masked, but its value still enters the products: it
    // must be a number.
    ggml_backend_buffer_clear(st.buf, 0);
    st.pos.assign(p_.stages.size(), 0);
    return st;
}

void MossCodecDecoder::reset_slot(int slot) {
    if (slot < 0 || size_t(slot) >= slots_.size()) {
        throw std::logic_error(std::string(kWhat) + ": slot " + std::to_string(slot) + " of " + std::to_string(slots_.size()));
    }
    Slot & st = slots_[size_t(slot)];
    if (!st.ctx) return;
    ggml_backend_buffer_clear(st.buf, 0);
    st.pos.assign(p_.stages.size(), 0);
}

std::vector<float> MossCodecDecoder::decode(int slot, const std::vector<int32_t> & codes) {
    metrics::Span span("codec_decode");
    const int64_t K = p_.n_codebooks, n_frames = int64_t(codes.size()) / K;
    if (codes.empty() || int64_t(codes.size()) != n_frames * K || n_frames > max_chunk_frames_) {
        throw std::logic_error(std::string(kWhat) + ": " + std::to_string(codes.size()) + " codes, not 1 to " +
                               std::to_string(max_chunk_frames_) + " frames of " + std::to_string(K));
    }
    for (int32_t code : codes) {
        if (code < 0 || uint32_t(code) >= p_.codebook_size) {
            throw std::runtime_error(std::string(kWhat) + ": code " + std::to_string(code) + " outside the codebook of " +
                                     std::to_string(p_.codebook_size));
        }
    }
    Slot & st = slot_state(slot);

    const int64_t D = p_.d_model, H = p_.n_heads, dh = D / H;
    const size_t  es = sizeof(float);
    ggml_context * c  = gr_.begin();
    ggml_cgraph *  gf = nullptr;

    // the frames' vectors: the sum over the codebooks of the chosen vector, projected
    ggml_tensor * in_codes = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_frames, K); // codebook after codebook
    ggml_set_input(in_codes);
    ggml_tensor * x = nullptr;
    for (int64_t k = 0; k < K; ++k) {
        ggml_tensor * ids = ggml_view_1d(c, in_codes, n_frames, size_t(k) * size_t(n_frames) * sizeof(int32_t));
        ggml_tensor * e   = ggml_get_rows(c, w_.codebook[size_t(k)], ids); // (codebook_dim, n)
        e = ggml_add(c, ggml_mul_mat(c, w_.vq_out_w[size_t(k)], e), w_.vq_out_b[size_t(k)]);
        x = x ? ggml_add(c, x, e) : e;
    }
    x = ggml_add(c, ggml_mul_mat(c, w_.out_w, x), w_.out_b); // (code_dim, n)
    x = unpatch(c, x, p_.first_patch);

    struct MaskInput {
        ggml_tensor * mask, * pos;
        size_t        stage;
        int64_t       T;
    };
    std::vector<MaskInput> inputs;

    for (size_t s = 0; s < p_.stages.size(); ++s) {
        const MossCodecParams::Stage & stage = p_.stages[s];
        const int64_t T = x->ne[1], R = ring(s);
        const int64_t first = st.pos[s] % R;            // where the chunk goes in the ring
        const int64_t n1    = std::min(T, R - first);   // tokens before the ring wraps

        ggml_tensor * mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, R, T);
        ggml_tensor * pos  = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);
        ggml_set_input(mask);
        ggml_set_input(pos);
        inputs.push_back({mask, pos, s, T});

        x = ggml_mul_mat(c, w_.stages[s].in, x); // (D, T)
        for (size_t l = 0; l < w_.stages[s].layers.size(); ++l) {
            const MossCodecWeights::Layer & layer = w_.stages[s].layers[l];
            ggml_tensor * k_ring = st.k[s][l], * v_ring = st.v[s][l];

            ggml_tensor * h   = layer_norm(c, x, layer.attn_norm_w, layer.attn_norm_b, stage.norm_eps);
            ggml_tensor * qkv = ggml_mul_mat(c, layer.attn_qkv, h); // (3 D, T): q, k, v
            ggml_tensor * q   = ggml_reshape_3d(c, rows(c, qkv, 0, D), dh, H, T);
            ggml_tensor * k   = ggml_reshape_3d(c, rows(c, qkv, D, D), dh, H, T);
            ggml_tensor * v   = rows(c, qkv, 2 * D, D); // (D, T)
            // adjacent pairs rotated by the token's position in the stream
            q = ggml_rope_ext(c, q, pos, nullptr, int(dh), GGML_ROPE_TYPE_NORMAL, 0, stage.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(c, k, pos, nullptr, int(dh), GGML_ROPE_TYPE_NORMAL, 0, stage.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // Into the ring, in two parts when it wraps. Keys position-major, values
            // transposed, (R, D), so that the second product reads them in place.
            k = ggml_cont_2d(c, k, D, T);
            const int64_t parts[2][3] = {{0, first, n1}, {n1, 0, T - n1}}; // from, to, tokens
            for (const auto & part : parts) {
                const int64_t src = part[0], dst = part[1], n = part[2];
                if (n == 0) continue;
                ggml_tensor * k_src = ggml_view_2d(c, k, D, n, k->nb[1], size_t(src) * k->nb[1]);
                ggml_tensor * v_src = ggml_view_2d(c, v, D, n, v->nb[1], size_t(src) * v->nb[1]);
                add_root(gr_, gf, ggml_cpy(c, k_src, ggml_view_2d(c, k_ring, D, n, es * size_t(D), es * size_t(D) * size_t(dst))));
                add_root(gr_, gf, ggml_cpy(c, ggml_transpose(c, v_src), ggml_view_2d(c, v_ring, n, D, es * size_t(R), es * size_t(dst))));
            }

            ggml_tensor * k_all = ggml_view_3d(c, k_ring, dh, R, H, es * size_t(D), es * size_t(dh), 0);
            ggml_tensor * v_all = ggml_view_3d(c, v_ring, R, dh, H, es * size_t(R), es * size_t(R) * size_t(dh), 0);
            ggml_tensor * kq    = ggml_mul_mat(c, k_all, ggml_permute(c, q, 0, 2, 1, 3)); // (R, T, H)
            kq = ggml_soft_max_ext(c, kq, mask, 1.0f / std::sqrt(float(dh)), 0.0f);
            ggml_tensor * a = ggml_mul_mat(c, v_all, kq); // (dh, T, H)
            a = ggml_cont_2d(c, ggml_permute(c, a, 0, 2, 1, 3), D, T);
            a = ggml_mul_mat(c, layer.attn_output, a);
            x = ggml_add(c, x, ggml_mul(c, a, layer.attn_scale));

            h = layer_norm(c, x, layer.ffn_norm_w, layer.ffn_norm_b, stage.norm_eps);
            h = ggml_mul_mat(c, layer.ffn_down, ggml_gelu_erf(c, ggml_mul_mat(c, layer.ffn_up, h)));
            x = ggml_add(c, x, ggml_mul(c, h, layer.ffn_scale));
        }
        x = ggml_mul_mat(c, w_.stages[s].out, x); // (output_dim, T)
        if (s + 1 < p_.stages.size()) x = unpatch(c, x, stage.patch);
        // the last stage: output_dim = patch, so its values in order are the samples
    }
    ggml_set_output(x);
    add_root(gr_, gf, x);
    gr_.alloc(gf);

    // codes: frame-major in, codebook-major to the graph
    std::vector<int32_t> by_codebook(codes.size());
    for (int64_t f = 0; f < n_frames; ++f) {
        for (int64_t k = 0; k < K; ++k) by_codebook[size_t(k * n_frames + f)] = codes[size_t(f * K + k)];
    }
    ggml_backend_tensor_set(in_codes, by_codebook.data(), 0, by_codebook.size() * sizeof(int32_t));

    // A token at position p attends to the positions p - context + 1 .. p. Place j of the
    // ring holds, once the chunk is written, the last position that is j modulo the ring.
    for (const MaskInput & in : inputs) {
        const int64_t R = ring(in.stage), context = p_.stages[in.stage].context;
        const int64_t first = st.pos[in.stage], last = first + in.T - 1;
        std::vector<float>   mask(size_t(R * in.T));
        std::vector<int32_t> pos(static_cast<size_t>(in.T));
        for (int64_t t = 0; t < in.T; ++t) {
            const int64_t p = first + t;
            pos[size_t(t)] = int32_t(p);
            for (int64_t j = 0; j < R; ++j) {
                const int64_t held = last - ((last - j) % R + R) % R; // negative: nothing yet
                const bool seen = held >= 0 && held <= p && p - held < context;
                mask[size_t(t * R + j)] = seen ? 0.0f : -INFINITY;
            }
        }
        ggml_backend_tensor_set(in.mask, mask.data(), 0, mask.size() * sizeof(float));
        ggml_backend_tensor_set(in.pos, pos.data(), 0, pos.size() * sizeof(int32_t));
    }

    gr_.compute(gf);
    for (const MaskInput & in : inputs) st.pos[in.stage] += in.T;

    std::vector<float> interleaved(size_t(ggml_nelements(x)));
    ggml_backend_tensor_get(x, interleaved.data(), 0, ggml_nbytes(x));
    const size_t ch = p_.channels;
    std::vector<float> pcm(interleaved.size() / ch);
    for (size_t i = 0; i < pcm.size(); ++i) {
        float sum = 0.0f;
        for (size_t k = 0; k < ch; ++k) sum += interleaved[i * ch + k];
        pcm[i] = sum / float(ch);
    }
    return pcm;
}

} // namespace vwedjat::layers
