// A small MOSS audio tokenizer decoder for tests: its hparams under `prefix` + "codec."
// and its tensors "codec.*", as a model's GGUF holds them. Two stages (2 layers, then 1);
// a frame of codes is 2, then 4 tokens and 12 samples of 2 channels; a token attends to
// 5 positions in the first stage and 7 in the second.

#pragma once

#include <ggml.h>
#include <gguf.h>

#include <cstdint>
#include <string>
#include <vector>

namespace moss_codec_fixture {

constexpr int kSampleRate = 100, kFrameSamples = 12, kChannels = 2;
constexpr int kCodeDim = 8, kRvqDim = 6, kCodebookDim = 4, kD = 8, kFf = 16;

inline void set_keys(gguf_context * g, const std::string & prefix, int codebook_size, float rope_base = 10000.0f,
                     float norm_eps = 1e-5f) {
    const std::string base = prefix + "codec.";
    auto u32 = [&](const std::string & key, uint32_t v) { gguf_set_val_u32(g, (base + key).c_str(), v); };
    u32("sample_rate", kSampleRate);
    u32("frame_length", kFrameSamples);
    u32("channel_count", kChannels);
    u32("code_dim", kCodeDim);
    u32("rvq_dim", kRvqDim);
    u32("codebook_dim", kCodebookDim);
    u32("codebook_size", uint32_t(codebook_size));
    u32("patch", 2);
    u32("stage_count", 2);
    gguf_set_val_str(g, (base + "quantizer").c_str(), "rlfq");
    struct Stage { uint32_t in, out, layers, patch; float context_s; };
    const Stage stages[] = {{4, 8, 2, 2, 0.3f}, {4, 6, 1, 6, 0.21f}};
    for (int s = 0; s < 2; ++s) {
        const std::string st = "stage." + std::to_string(s) + ".";
        u32(st + "input_length", stages[s].in);
        u32(st + "output_length", stages[s].out);
        u32(st + "block_count", stages[s].layers);
        u32(st + "patch", stages[s].patch);
        u32(st + "embedding_length", kD);
        u32(st + "feed_forward_length", kFf);
        u32(st + "attention.head_count", 2);
        gguf_set_val_f32(g, (base + st + "context_seconds").c_str(), stages[s].context_s);
        gguf_set_val_f32(g, (base + st + "rope.freq_base").c_str(), rope_base);
        gguf_set_val_f32(g, (base + st + "attention.layer_norm_epsilon").c_str(), norm_eps);
    }
}

// tensors of pseudo-random values, the same at every run; `ctx` must hold their data
inline void add_tensors(gguf_context * g, ggml_context * ctx, int n_codebooks, int codebook_size) {
    uint32_t seed = 12345;
    auto add = [&](const std::string & name, std::vector<int64_t> shape, float scale, float offset = 0.0f) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, int(shape.size()), shape.data());
        ggml_set_name(t, name.c_str());
        float * data = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            seed = seed * 1664525u + 1013904223u;
            data[i] = offset + scale * (float(seed >> 8) / float(1 << 23) - 1.0f);
        }
        gguf_add_tensor(g, t);
    };
    for (int k = 0; k < n_codebooks; ++k) {
        const std::string n = "codec.vq." + std::to_string(k) + ".";
        add(n + "codebook.weight", {kCodebookDim, codebook_size}, 1.0f);
        add(n + "out.weight", {kCodebookDim, kRvqDim}, 0.5f);
        add(n + "out.bias", {kRvqDim}, 0.1f);
    }
    add("codec.vq_out.weight", {kRvqDim, kCodeDim}, 0.5f);
    add("codec.vq_out.bias", {kCodeDim}, 0.1f);
    const int in[] = {4, 4}, out[] = {8, 6}, layers[] = {2, 1};
    for (int s = 0; s < 2; ++s) {
        const std::string n = "codec.dec." + std::to_string(s) + ".";
        add(n + "in.weight", {in[s], kD}, 0.5f);
        add(n + "out.weight", {kD, out[s]}, 0.5f);
        for (int l = 0; l < layers[s]; ++l) {
            const std::string ln = n + "blk." + std::to_string(l) + ".";
            add(ln + "attn_norm.weight", {kD}, 0.1f, 1.0f);
            add(ln + "attn_norm.bias", {kD}, 0.1f);
            add(ln + "ffn_norm.weight", {kD}, 0.1f, 1.0f);
            add(ln + "ffn_norm.bias", {kD}, 0.1f);
            add(ln + "attn_qkv.weight", {kD, 3 * kD}, 0.7f);
            add(ln + "attn_output.weight", {kD, kD}, 0.7f);
            add(ln + "ffn_up.weight", {kD, kFf}, 0.5f);
            add(ln + "ffn_down.weight", {kFf, kD}, 0.5f);
            add(ln + "attn_scale", {kD}, 0.2f, 0.6f);
            add(ln + "ffn_scale", {kD}, 0.2f, 0.6f);
        }
    }
}

} // namespace moss_codec_fixture
