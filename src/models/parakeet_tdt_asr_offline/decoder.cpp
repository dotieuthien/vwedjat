// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from Hugging Face transformers (Apache-2.0):
// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
//
// Modified for vwedjat.
//
// TDT (token-and-duration transducer) decoder. Predictor: LSTM over the emitted tokens
// (blank at the start). Joint: relu(joint.enc(frame) + joint.pred(predictor)) -> token
// logits and duration logits. Greedy: at a frame, the best token and the best duration;
// the search moves on by that many frames, so it reads a fraction of them. The encoder
// already applied joint.enc. The predictor state only advances on a non-blank token.
// Predictor and joint network run as one graph a round: a round trip to the device per
// round, not two.

#include "models/parakeet_tdt_asr_offline/parakeet_tdt_asr_offline.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace vwedjat::parakeet_tdt_asr_offline {

DecoderWeights DecoderWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t h = p.pred_hidden, j = p.joint_dim, v = p.vocab_size;
    DecoderWeights w;
    w.embed = ml.require("decoder.prediction.embed.weight", {p.pred_embd, v});
    for (uint32_t i = 0; i < p.pred_layers; ++i) {
        const std::string pre = "decoder.prediction.dec_rnn.lstm.";
        const std::string l   = "_l" + std::to_string(i);
        const int64_t     in  = i == 0 ? p.pred_embd : h;
        w.lstm.push_back({
            ml.require(pre + "ih" + l + ".weight", {in, 4 * h}),
            ml.require(pre + "hh" + l + ".weight", {h, 4 * h}),
            ml.require(pre + "ih" + l + ".bias", {4 * h}),
            ml.require(pre + "hh" + l + ".bias", {4 * h}),
        });
    }
    w.joint_enc_w  = ml.require("joint.enc.weight", {p.n_embd, j});
    w.joint_enc_b  = ml.require("joint.enc.bias", {j});
    w.joint_pred_w = ml.require("joint.pred.weight", {h, j});
    w.joint_pred_b = ml.require("joint.pred.bias", {j});
    // one logit per token (blank last), then one per duration
    const int64_t n_out = v + int64_t(p.durations.size());
    w.joint_out_w  = ml.require("joint.joint_net.2.weight", {j, n_out});
    w.joint_out_b  = ml.require("joint.joint_net.2.bias", {n_out});
    return w;
}

bool tdt_step(TdtCursor & c, int32_t token, int32_t duration, int32_t blank, int max_symbols) {
    if (token == blank) {
        c.t += std::max(duration, 1); // a blank that stays would be predicted again
        c.symbols = 0;
        return false;
    }
    if (duration > 0) {
        c.t += duration;
        c.symbols = 0;
    } else if (++c.symbols >= max_symbols) {
        c.t += 1;
        c.symbols = 0;
    }
    return true;
}

namespace {

// Frames of an utterance the joint network scores per round, from the one the search is
// at. A token spans a few frames and changes the predictor, so a round ends at the first
// token: the frames far ahead are rarely read.
constexpr int kWindow = 4;

// One step of an LSTM layer for a batch: x [in, B], h_prev and c_prev [H, B] (contiguous).
// Returns h [H, B] and sets *c.
ggml_tensor * lstm_cell(ggml_context * ctx, const LstmWeights & w, ggml_tensor * x, ggml_tensor * h_prev,
                        ggml_tensor * c_prev, ggml_tensor ** c) {
    const int64_t H = h_prev->ne[0], B = h_prev->ne[1];
    ggml_tensor * ih    = ggml_add(ctx, ggml_mul_mat(ctx, w.w_ih, x), w.b_ih);
    ggml_tensor * hh    = ggml_add(ctx, ggml_mul_mat(ctx, w.w_hh, h_prev), w.b_hh);
    ggml_tensor * gates = ggml_add(ctx, ih, hh); // [4 H, B]
    // H rows of each column, from row `first`
    auto rows = [&](int64_t first) {
        return ggml_cont(ctx, ggml_view_2d(ctx, gates, H, B, gates->nb[1], size_t(first) * ggml_element_size(gates)));
    };
    ggml_tensor * ig = ggml_sigmoid(ctx, rows(0));
    ggml_tensor * fg = ggml_sigmoid(ctx, rows(H));
    ggml_tensor * gg = ggml_tanh(ctx, rows(2 * H));
    ggml_tensor * og = ggml_sigmoid(ctx, rows(3 * H));
    *c = ggml_add(ctx, ggml_mul(ctx, fg, c_prev), ggml_mul(ctx, ig, gg));
    return ggml_mul(ctx, og, ggml_tanh(ctx, *c));
}

} // namespace

Decoder::Decoder(const Shared & s, GraphRunner & gr) : s_(s), gr_(gr) {}

// One round for each item, in one graph: the LSTM step on its prev from its state (the
// result goes to its next), then the best token and the best duration (its index in
// Params::durations) of its kWindow frames against that prediction. frames: kWindow
// frames of joint_dim floats per item. B is the batch: one column per item in the
// predictor, kWindow columns in the joint network.
void Decoder::step(const std::vector<Item *> & items, const std::vector<float> & frames, std::vector<int32_t> & tokens,
                   std::vector<int32_t> & durations) {
    metrics::Span span("step");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t H = p.pred_hidden, B = int64_t(items.size()), n_state = 2 * H * p.pred_layers, J = p.joint_dim;
    const int64_t V = p.vocab_size, D = int64_t(p.durations.size()), W = kWindow;

    // The batch shrinks as utterances end: a graph per size, built and allocated once
    const uint64_t key = uint64_t(B);
    const size_t es = sizeof(float);
    StepGraph & graph = graphs_[B];
    if (!graph.gf || graph.generation != gr_.generation(key)) {
        ggml_context * ctx = gr_.begin(key, 96 + 32 * size_t(p.pred_layers));
        ggml_tensor * tok   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_state, B);
        ggml_tensor * enc   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, J, W, B);
        for (ggml_tensor * t : {tok, state, enc}) ggml_set_input(t);

        // H rows of each column, from row `first`
        auto rows = [&](int64_t first) {
            return ggml_cont(ctx, ggml_view_2d(ctx, state, H, B, state->nb[1], size_t(first) * es));
        };
        ggml_tensor * x = ggml_get_rows(ctx, w.embed, tok); // [pred_embd, B]
        std::vector<ggml_tensor *> outs;
        for (uint32_t l = 0; l < p.pred_layers; ++l) {
            ggml_tensor * c = nullptr;
            ggml_tensor * h = lstm_cell(ctx, w.lstm[l], x, rows(int64_t(2 * l) * H), rows(int64_t(2 * l + 1) * H), &c);
            ggml_set_output(h);
            ggml_set_output(c);
            outs.push_back(h);
            outs.push_back(c);
            x = h;
        }
        ggml_tensor * pred = ggml_add(ctx, ggml_mul_mat(ctx, w.joint_pred_w, x), w.joint_pred_b); // [joint_dim, B]
        // an item's prediction against each of its frames
        ggml_tensor * act    = ggml_relu(ctx, ggml_add(ctx, enc, ggml_reshape_3d(ctx, pred, J, 1, B)));
        ggml_tensor * logits = ggml_add(ctx, ggml_mul_mat(ctx, w.joint_out_w, ggml_reshape_2d(ctx, act, J, W * B)), w.joint_out_b); // [V + D, W * B]
        ggml_tensor * token    = ggml_argmax(ctx, ggml_cont(ctx, ggml_view_2d(ctx, logits, V, W * B, logits->nb[1], 0)));
        ggml_tensor * duration = ggml_argmax(ctx, ggml_cont(ctx, ggml_view_2d(ctx, logits, D, W * B, logits->nb[1],
                                                                              size_t(V) * ggml_element_size(logits))));
        ggml_set_output(token);
        ggml_set_output(duration);

        ggml_cgraph * gf = gr_.graph(token);
        ggml_build_forward_expand(gf, duration);
        for (ggml_tensor * t : outs) ggml_build_forward_expand(gf, t);
        gr_.alloc(gf);
        graph = {gr_.generation(key), gf, tok, state, enc, token, duration, outs};
    }

    std::vector<int32_t> toks(static_cast<size_t>(B));
    std::vector<float>   states(size_t(n_state * B));
    for (int64_t b = 0; b < B; ++b) {
        const Item & it = *items[size_t(b)];
        toks[size_t(b)] = it.prev;
        std::copy(it.state.begin(), it.state.end(), states.begin() + b * n_state);
    }
    ggml_backend_tensor_set(graph.tok, toks.data(), 0, ggml_nbytes(graph.tok));
    ggml_backend_tensor_set(graph.state, states.data(), 0, ggml_nbytes(graph.state));
    ggml_backend_tensor_set(graph.enc, frames.data(), 0, ggml_nbytes(graph.enc));
    gr_.compute(graph.gf);

    tokens.resize(size_t(W * B));
    durations.resize(size_t(W * B));
    ggml_backend_tensor_get(graph.token, tokens.data(), 0, ggml_nbytes(graph.token));
    ggml_backend_tensor_get(graph.duration, durations.data(), 0, ggml_nbytes(graph.duration));
    std::vector<float> buf(size_t(H * B));
    for (Item * it : items) it->next.resize(size_t(n_state));
    for (size_t i = 0; i < graph.outs.size(); ++i) {
        ggml_backend_tensor_get(graph.outs[i], buf.data(), 0, ggml_nbytes(graph.outs[i]));
        for (int64_t b = 0; b < B; ++b) {
            std::copy_n(buf.begin() + b * H, H, items[size_t(b)]->next.begin() + std::ptrdiff_t(i) * H);
        }
    }
}

std::vector<std::vector<int32_t>> Decoder::greedy(const std::vector<const float *> & enc, const std::vector<int> & n_frames) {
    metrics::Span span("decoder"); // the rounds of a batch
    const Params & p = s_.p;
    const int32_t blank = int32_t(p.blank_id);
    const size_t  J = p.joint_dim;
    if (enc.size() != n_frames.size()) {
        throw std::logic_error("parakeet-tdt-asr-offline: " + std::to_string(enc.size()) + " utterances and " +
                               std::to_string(n_frames.size()) + " lengths");
    }

    std::vector<Item> work(enc.size());
    for (Item & it : work) {
        it.state.assign(size_t(2) * p.pred_hidden * p.pred_layers, 0.0f);
        it.prev = blank;
    }
    std::vector<std::vector<int32_t>> found(enc.size());

    // Each round, for every unfinished utterance: the predictor from its last token, and
    // the joint network on its next frames. With the prediction fixed, the joint of those
    // frames is independent: the search walks them, blank by blank, until a token. A token
    // changes the predictor, so the utterance's next round starts where the token left it.
    // After a round of blanks the predictor gives the same again.
    std::vector<Item *>  items;
    std::vector<size_t>  active;
    std::vector<int>     counts;
    std::vector<float>   frames;
    std::vector<int32_t> tokens, durations;
    for (;;) {
        items.clear();
        active.clear();
        counts.clear();
        frames.clear();
        for (size_t i = 0; i < work.size(); ++i) {
            Item & it = work[i];
            if (it.at.t >= n_frames[i]) continue;
            const int count = std::min(kWindow, n_frames[i] - it.at.t);
            frames.insert(frames.end(), enc[i] + size_t(it.at.t) * J, enc[i] + size_t(it.at.t + count) * J);
            frames.resize(frames.size() + size_t(kWindow - count) * J, 0.0f); // past the end: not read
            items.push_back(&it);
            active.push_back(i);
            counts.push_back(count);
        }
        if (active.empty()) break;
        step(items, frames, tokens, durations);

        for (size_t a = 0; a < active.size(); ++a) {
            Item &    it    = work[active[a]];
            const int first = it.at.t;
            while (it.at.t - first < counts[a]) {
                const size_t  k     = a * size_t(kWindow) + size_t(it.at.t - first);
                const int32_t token = tokens[k];
                if (!tdt_step(it.at, token, p.durations[size_t(durations[k])], blank, int(p.max_symbols))) continue;
                found[active[a]].push_back(token);
                it.prev = token;
                it.state.swap(it.next); // commit the state the prediction from `prev` produced
                break;
            }
        }
    }
    return found;
}

std::string Decoder::detokenize(const std::vector<int32_t> & tokens) const {
    std::string out;
    for (int32_t id : tokens) {
        if (id < 0 || size_t(id) >= s_.vocab.size()) continue;
        const std::string & piece = s_.vocab[size_t(id)];
        if (piece == "<unk>" || piece == "<pad>") continue;
        if (piece.size() >= 4 && piece.compare(0, 2, "<|") == 0 && piece.compare(piece.size() - 2, 2, "|>") == 0) continue;
        for (size_t i = 0; i < piece.size();) {
            // U+2581 ("▁") starts a word
            if (i + 2 < piece.size() && uint8_t(piece[i]) == 0xE2 && uint8_t(piece[i + 1]) == 0x96 && uint8_t(piece[i + 2]) == 0x81) {
                if (!out.empty()) out.push_back(' ');
                i += 3;
            } else {
                out.push_back(piece[i++]);
            }
        }
    }
    return out;
}

} // namespace vwedjat::parakeet_tdt_asr_offline
