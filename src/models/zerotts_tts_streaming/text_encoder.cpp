// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// The ZeroTTS text encoder: the tokens of a segment, each attending to all of them, with
// RoPE. No attention mask: a segment is encoded without padding. backbone.cpp has the
// layout of the tensors.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include <cmath>

namespace vwedjat::zerotts_tts_streaming {

ggml_tensor * TextEncoder::build(ggml_context * c, ggml_tensor * ids, ggml_tensor * pos, const std::vector<int> & lengths) const {
    const Params & p = s_.p;
    const BackboneWeights & w = s_.backbone;
    const int d_model = int(p.d_model), n_heads = int(p.n_heads), d_head = d_model / n_heads;
    int n_all = 0; // tokens of every segment
    for (const int n : lengths) n_all += n;

    // `n` tokens from token `at` of a (d_head, n_heads, tokens) tensor
    auto tokens = [&](ggml_tensor * t, int at, int n) {
        return ggml_view_3d(c, t, d_head, n_heads, n, t->nb[1], t->nb[2], size_t(at) * t->nb[2]);
    };
    const float scale = 1.0f / std::sqrt(float(d_head));

    ggml_tensor * x = ggml_get_rows(c, w.text_embed, ids); // (d, tokens)
    for (const TextLayer & l : w.txt) {
        ggml_tensor * a = layer_norm(c, x, l.norm_attn, p.layer_norm_eps);
        ggml_tensor * q = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, l.attn.q, a), d_head, n_heads, n_all), pos, d_head, p.rope_theta);
        ggml_tensor * k = rope(c, ggml_reshape_3d(c, ggml_mul_mat(c, l.attn.k, a), d_head, n_heads, n_all), pos, d_head, p.rope_theta);
        ggml_tensor * v = ggml_reshape_3d(c, ggml_mul_mat(c, l.attn.v, a), d_head, n_heads, n_all);
        ggml_tensor * all = nullptr; // (d_model, tokens), segment after segment
        int at = 0;
        for (const int n : lengths) {
            ggml_tensor * qp = ggml_permute(c, tokens(q, at, n), 0, 2, 1, 3); // (dh, n, H)
            ggml_tensor * kp = ggml_permute(c, tokens(k, at, n), 0, 2, 1, 3);
            ggml_tensor * kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), nullptr, scale, 0.0f); // (n, n, H)
            ggml_tensor * vt = ggml_cont(c, ggml_permute(c, tokens(v, at, n), 1, 2, 0, 3));         // (n, dh, H)
            ggml_tensor * own = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, vt, kq), 0, 2, 1, 3), d_model, n);
            all = all ? ggml_concat(c, all, own, 1) : own;
            at += n;
        }
        x = ggml_add(c, x, ggml_mul_mat(c, l.attn.o, all));
        ggml_tensor * f = layer_norm(c, x, l.norm_ffn, p.layer_norm_eps);
        x = ggml_add(c, x, feed_forward(c, f, l.ffn));
    }
    return layer_norm(c, x, w.text_ln_f, p.layer_norm_eps);
}

} // namespace vwedjat::zerotts_tts_streaming
