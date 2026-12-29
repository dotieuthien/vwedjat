// Copyright (c) 2026 ZeroWeight AI
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// The ZeroTTS backbone: a bidirectional text encoder (text_encoder.cpp), a causal global
// decoder over [voice | <soa> | frames] that cross-attends to the text (global_decoder.cpp),
// and a depth decoder that draws the channels of one frame, the control channel and then
// the codebooks, from the global hidden state (depth_decoder.cpp). Here: their weights,
// what their layers are built from, and the three together, a segment per slot.
//
// Layout:
//   - a Linear weight is {in, out}, as ggml_mul_mat takes it on its left;
//   - activations are (d_model, n_tokens); heads split as (d_head, n_heads, n_tokens);
//   - a K cache is position-major: element (dh, h, p) at p * d_model + h * d_head + dh.
//     A V cache is stored transposed, (n_ctx, d_model), so that the second product of
//     the attention reads it in place.
//
// A frame costs the reading of the weights, not the arithmetic: a matrix times the
// vectors of several requests takes the time of one. So the requests of a round go
// through every weight together. The depth decoder decodes their frames in one pass: its
// cache is only that frame's, a column per request. The global decoder steps them in one
// pass too: the caches of the slots follow each other, and its attention reads those of
// the slots of a step in one product, each column its own slot's.
//
// A slot holds one segment, the text has no padding, and the caches only hold positions
// already written, in causal order: no attention mask, but in a step of the global decoder
// whose slots are not as far as each other, or whose texts are not as long. The voice
// latents attend to each other in both directions and not to the text, which is what
// running them as one pass of their own, without cross-attention, computes.

#include "models/zerotts_tts_streaming/zerotts_tts_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace vwedjat::zerotts_tts_streaming {

//
// what the layers are built from
//

void add_root(GraphRunner & gr, ggml_cgraph *& gf, ggml_tensor * t) {
    if (!gf) gf = gr.graph(t);
    else     ggml_build_forward_expand(gf, t);
}

ggml_tensor * layer_norm(ggml_context * c, ggml_tensor * x, const Norm & n, float eps) {
    x = ggml_norm(c, x, eps);
    x = ggml_mul(c, x, n.w);
    return ggml_add(c, x, n.b);
}

ggml_tensor * feed_forward(ggml_context * c, ggml_tensor * x, const Ffn & f) {
    x = ggml_add(c, ggml_mul_mat(c, f.up_w, x), f.up_b);
    x = ggml_silu(c, x);
    return ggml_add(c, ggml_mul_mat(c, f.down_w, x), f.down_b);
}

// The model rotates adjacent pairs (c s c s ...): GGML_ROPE_TYPE_NORMAL. NEOX's halves
// would run and give worse audio.
ggml_tensor * rope(ggml_context * c, ggml_tensor * x, ggml_tensor * pos, int d_head, float theta) {
    return ggml_rope_ext(c, x, pos, nullptr, d_head, GGML_ROPE_TYPE_NORMAL, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

void set_i32(ggml_tensor * t, const std::vector<int32_t> & v) {
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(int32_t));
}

//
// weights
//

BackboneWeights BackboneWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t d = p.d_model;
    auto norm = [&](const std::string & name) { return Norm{ml.require(name + ".weight", {d}), ml.require(name + ".bias", {d})}; };
    auto attn = [&](const std::string & prefix) {
        return Attn{ml.require(prefix + "_q.weight", {d, d}), ml.require(prefix + "_k.weight", {d, d}),
                    ml.require(prefix + "_v.weight", {d, d}), ml.require(prefix + "_o.weight", {d, d})};
    };
    auto ffn = [&](const std::string & layer, int64_t ff) {
        return Ffn{ml.require(layer + ".ffn_up.weight", {d, ff}), ml.require(layer + ".ffn_up.bias", {ff}),
                   ml.require(layer + ".ffn_down.weight", {ff, d}), ml.require(layer + ".ffn_down.bias", {d})};
    };

    BackboneWeights w;
    w.text_embed  = ml.require("text_embed.weight", {d, p.vocab_size});
    w.text_ln_f   = norm("text_ln_f");
    w.ln_f        = norm("ln_f");
    w.depth_embed = ml.require("local.depth_embed", {d, p.n_depth});
    w.local_ln_f  = norm("local.ln_f");
    ml.ignore_prefix("text_mask_embed"); // training only: the embedding of a masked text token

    for (uint32_t i = 0; i < p.n_layers; ++i) {
        const std::string t = "txt." + std::to_string(i);
        TextLayer txt;
        txt.norm_attn = norm(t + ".norm_attn");
        txt.attn      = attn(t + ".attn");
        txt.norm_ffn  = norm(t + ".norm_ffn");
        txt.ffn       = ffn(t, p.d_ff);
        w.txt.push_back(txt);

        const std::string s = "dec." + std::to_string(i);
        DecLayer dec;
        dec.norm_self    = norm(s + ".norm_self");
        dec.self         = attn(s + ".self");
        dec.norm_cross   = norm(s + ".norm_cross");
        dec.norm_context = norm(s + ".norm_context");
        dec.cross        = attn(s + ".cross");
        dec.norm_ffn     = norm(s + ".norm_ffn");
        dec.ffn          = ffn(s, p.d_ff);
        w.dec.push_back(dec);
    }
    for (uint32_t i = 0; i < p.local_n_layers; ++i) {
        const std::string l = "loc." + std::to_string(i);
        LocalLayer loc;
        loc.norm_attn = norm(l + ".norm_attn");
        loc.attn      = attn(l + ".attn");
        loc.norm_ffn  = norm(l + ".norm_ffn");
        loc.ffn       = ffn(l, p.local_d_ff);
        w.loc.push_back(loc);
    }
    for (uint32_t k = 0; k < p.num_codebooks; ++k) {
        // one row more than the codes: the padding code of training, never fed here
        w.audio_embed.push_back(ml.require("audio_embed." + std::to_string(k) + ".weight", {d, p.codebook_size + 1}));
        w.audio_head.push_back(ml.require("audio_head." + std::to_string(k) + ".weight", {d, p.codebook_size}));
    }
    return w;
}

//
// the three together
//

Backbone::Backbone(const Shared & s, GraphRunner & gr, int max_slots, int max_batch)
    : s_(s), gr_(gr), text_encoder_(s), global_decoder_(s, gr, max_slots), depth_decoder_(s, gr, max_slots, max_batch) {}

size_t Backbone::slot_bytes(const Params & p) {
    return GlobalDecoder::slot_bytes(p);
}

void Backbone::begin(int slot, const std::vector<int32_t> & text_ids, const float * voice) {
    begin(std::vector<Segment>{{slot, &text_ids, voice}});
}

void Backbone::begin(const std::vector<Segment> & segments) {
    const Params & p = s_.p;
    for (size_t i = 0; i < segments.size(); ++i) {
        const std::vector<int32_t> & text_ids = *segments[i].text_ids;
        if (text_ids.empty() || text_ids.size() > p.max_text) {
            throw std::runtime_error(std::string(kName) + ": a segment of " + std::to_string(text_ids.size()) +
                                     " text tokens, not 1 to " + std::to_string(p.max_text));
        }
        for (int32_t id : text_ids) {
            if (id < 0 || uint32_t(id) >= p.vocab_size) {
                throw std::runtime_error(std::string(kName) + ": text token " + std::to_string(id) + " outside the vocabulary of " +
                                         std::to_string(p.vocab_size));
            }
        }
        for (size_t other = 0; other < i; ++other) {
            if (segments[other].slot == segments[i].slot) {
                throw std::logic_error(std::string(kName) + ": slot " + std::to_string(segments[i].slot) + " twice in a begin()");
            }
        }
        const int preset = segments[i].preset;
        if (preset >= 0 ? size_t(preset) >= s_.voices.size() || segments[i].voice : !segments[i].voice) {
            throw std::logic_error(std::string(kName) + ": a segment takes latents or one of the checkpoint's " +
                                   std::to_string(s_.voices.size()) + " voices (preset " + std::to_string(preset) + ")");
        }
    }
    // a graph holds so many nodes: a segment's attention is some 20 of them a layer of the text encoder
    const size_t most = 32;
    for (size_t first = 0; first < segments.size(); first += most) {
        const size_t last = std::min(segments.size(), first + most);
        std::vector<int>                      slots;
        std::vector<GlobalDecoder::VoiceItem> voices;
        for (size_t i = first; i < last; ++i) {
            global_decoder_.reset(segments[i].slot);
            depth_decoder_.reset(segments[i].slot);
            slots.push_back(segments[i].slot);
            voices.push_back({segments[i].slot, segments[i].voice, segments[i].preset});
        }
        run_text(segments, first, last);
        global_decoder_.voices(voices);
        global_decoder_.soa(slots);
    }
}

// The tokens of the segments follow each other: the text encoder's products with the
// weights take them all at once, and the global decoder keeps what its cross-attention
// reads of them.
void Backbone::run_text(const std::vector<Segment> & segments, size_t first, size_t last) {
    metrics::Span span("text_encoder");
    std::vector<int>     slots, lengths;
    std::vector<int32_t> all_ids, positions;
    for (size_t i = first; i < last; ++i) {
        const std::vector<int32_t> & text = *segments[i].text_ids;
        slots.push_back(segments[i].slot);
        lengths.push_back(int(text.size()));
        all_ids.insert(all_ids.end(), text.begin(), text.end());
        for (size_t t = 0; t < text.size(); ++t) positions.push_back(int32_t(t));
    }

    ggml_context * c  = gr_.begin(kTextGraph);
    ggml_cgraph *  gf = nullptr;
    ggml_tensor * in_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, int64_t(all_ids.size()));
    ggml_tensor * in_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, int64_t(all_ids.size())); // a token's place in its own segment
    ggml_set_input(in_ids);
    ggml_set_input(in_pos);
    ggml_tensor * states = text_encoder_.build(c, in_ids, in_pos, lengths);
    global_decoder_.cache_text(c, gf, states, in_pos, slots, lengths);

    gr_.alloc(gf);
    set_i32(in_ids, all_ids);
    set_i32(in_pos, positions);
    gr_.compute(gf);
}

void Backbone::frames(std::vector<FrameItem> & items, const Sampling & sampling) {
    std::vector<const float *> hidden;
    for (const FrameItem & item : items) {
        if (!global_decoder_.begun(item.slot)) throw std::logic_error(std::string(kName) + ": frame() before begin()");
        hidden.push_back(global_decoder_.hidden(item.slot).data());
    }
    depth_decoder_.frames(items, hidden, sampling);
}

bool Backbone::frame(int slot, bool forbid_eoa, const Sampling & sampling, float ctrl_u, const float * audio_u, int32_t * codes,
                     const int32_t * forced) {
    std::vector<FrameItem> one = {{slot, forbid_eoa, ctrl_u, audio_u, codes, forced, false}};
    frames(one, sampling);
    return one[0].eoa;
}

void Backbone::advance(const std::vector<StepItem> & items) {
    global_decoder_.advance(items);
}

void Backbone::advance(int slot, const int32_t * codes) {
    advance(std::vector<StepItem>{{slot, codes}});
}

} // namespace vwedjat::zerotts_tts_streaming
