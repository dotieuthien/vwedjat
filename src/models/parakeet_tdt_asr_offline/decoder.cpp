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

// GraphRunner keys: the predictor by its batch, the joint network by its frames
constexpr uint64_t kPredictorKey = 0, kJointKey = uint64_t(1) << 32;

// Frames of an utterance the joint network scores per round, from the one the search is
// at. A token spans a few frames and changes the predictor, so the scores of the frames
// far ahead are rarely read: a round stops at the first token.
constexpr int kWindow = 8;

} // namespace

Decoder::Decoder(const Shared & s, GraphRunner & gr) : s_(s), gr_(gr) {}

// One LSTM step for each item, on its prev from its state; the results go to its
// next / pred. B is the batch: one column per item.
void Decoder::predict(const std::vector<Item *> & items) {
    metrics::Span span("predictor");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t H = p.pred_hidden, B = int64_t(items.size()), n_state = 2 * H * p.pred_layers;

    // The batch changes from step to step: a graph per size, built and allocated once
    const uint64_t key = kPredictorKey + uint64_t(B);
    const size_t es = sizeof(float);
    PredictorGraph & graph = predictor_graphs_[B];
    if (!graph.gf || graph.generation != gr_.generation(key)) {
        ggml_context * ctx = gr_.begin(key, 64 + 32 * size_t(p.pred_layers));
        ggml_tensor * tok   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_state, B);
        ggml_set_input(tok);
        ggml_set_input(state);

        // H rows of each column, from row `first`
        auto rows = [&](int64_t first) {
            return ggml_cont(ctx, ggml_view_2d(ctx, state, H, B, state->nb[1], size_t(first) * es));
        };
        ggml_tensor * x = ggml_get_rows(ctx, w.embed, tok); // [pred_embd, B]
        std::vector<ggml_tensor *> outs;
        for (uint32_t l = 0; l < p.pred_layers; ++l) {
            ggml_tensor * c = nullptr;
            ggml_tensor * h = layers::lstm_cell(ctx, w.lstm[l], x, rows(int64_t(2 * l) * H), rows(int64_t(2 * l + 1) * H), &c);
            ggml_set_output(h);
            ggml_set_output(c);
            outs.push_back(h);
            outs.push_back(c);
            x = h;
        }
        ggml_tensor * pred = ggml_add(ctx, ggml_mul_mat(ctx, w.joint_pred_w, x), w.joint_pred_b); // [joint_dim, B]
        ggml_set_output(pred);

        ggml_cgraph * gf = gr_.graph(pred);
        for (ggml_tensor * t : outs) ggml_build_forward_expand(gf, t);
        gr_.alloc(gf);
        graph = {gr_.generation(key), gf, tok, state, pred, outs};
    }

    std::vector<int32_t> toks(static_cast<size_t>(B));
    for (int64_t b = 0; b < B; ++b) {
        const Item & it = *items[size_t(b)];
        toks[size_t(b)] = it.prev;
        ggml_backend_tensor_set(graph.state, it.state.data(), size_t(b * n_state) * es, size_t(n_state) * es);
    }
    ggml_backend_tensor_set(graph.tok, toks.data(), 0, ggml_nbytes(graph.tok));
    gr_.compute(graph.gf);

    std::vector<float> buf(size_t(std::max<int64_t>(H, p.joint_dim) * B));
    for (Item * it : items) it->next.resize(size_t(n_state));
    for (size_t i = 0; i < graph.outs.size(); ++i) {
        ggml_backend_tensor_get(graph.outs[i], buf.data(), 0, ggml_nbytes(graph.outs[i]));
        for (int64_t b = 0; b < B; ++b) {
            std::copy_n(buf.begin() + b * H, H, items[size_t(b)]->next.begin() + std::ptrdiff_t(i) * H);
        }
    }
    ggml_backend_tensor_get(graph.pred, buf.data(), 0, ggml_nbytes(graph.pred));
    for (int64_t b = 0; b < B; ++b) {
        items[size_t(b)]->pred.assign(buf.begin() + b * p.joint_dim, buf.begin() + (b + 1) * p.joint_dim);
    }
}

// The best token and the best duration (its index in Params::durations) of each of n
// encoder frames, column i against the predictor output in column i of `pred`.
void Decoder::joint_argmax(const std::vector<float> & enc, const std::vector<float> & pred, int n, std::vector<int32_t> & tokens,
                           std::vector<int32_t> & durations) {
    metrics::Span span("joint");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t V = p.vocab_size, D = int64_t(p.durations.size());
    const size_t  J = p.joint_dim;

    // a graph per power of two of frames, the columns past n unused: the rounds of a
    // search have many sizes, and the shapes in use stay few
    int cols = 1;
    while (cols < n) cols *= 2;
    const uint64_t key = kJointKey + uint64_t(cols);
    JointGraph & graph = joint_graphs_[cols];
    if (!graph.gf || graph.generation != gr_.generation(key)) {
        ggml_context * ctx = gr_.begin(key, 64);
        ggml_tensor * e = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.joint_dim, cols);
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.joint_dim, cols);
        ggml_set_input(e);
        ggml_set_input(g);
        ggml_tensor * act    = ggml_relu(ctx, ggml_add(ctx, e, g));
        ggml_tensor * logits = ggml_add(ctx, ggml_mul_mat(ctx, w.joint_out_w, act), w.joint_out_b); // [V + D, cols]
        ggml_tensor * token    = ggml_argmax(ctx, ggml_cont(ctx, ggml_view_2d(ctx, logits, V, cols, logits->nb[1], 0)));
        ggml_tensor * duration = ggml_argmax(ctx, ggml_cont(ctx, ggml_view_2d(ctx, logits, D, cols, logits->nb[1],
                                                                              size_t(V) * ggml_element_size(logits))));
        ggml_set_output(token);
        ggml_set_output(duration);
        ggml_cgraph * gf = gr_.graph(token);
        ggml_build_forward_expand(gf, duration);
        gr_.alloc(gf);
        graph = {gr_.generation(key), gf, e, g, token, duration};
    }
    std::vector<float> zeros;
    auto set = [&](ggml_tensor * t, const std::vector<float> & data) {
        ggml_backend_tensor_set(t, data.data(), 0, size_t(n) * J * sizeof(float));
        if (cols > n) {
            zeros.assign(size_t(cols - n) * J, 0.0f);
            ggml_backend_tensor_set(t, zeros.data(), size_t(n) * J * sizeof(float), zeros.size() * sizeof(float));
        }
    };
    set(graph.e, enc);
    set(graph.g, pred);
    gr_.compute(graph.gf);
    tokens.resize(size_t(cols));
    durations.resize(size_t(cols));
    ggml_backend_tensor_get(graph.token, tokens.data(), 0, ggml_nbytes(graph.token));
    ggml_backend_tensor_get(graph.duration, durations.data(), 0, ggml_nbytes(graph.duration));
}

std::vector<std::vector<int32_t>> Decoder::greedy(const std::vector<const float *> & enc, const std::vector<int> & n_frames) {
    metrics::Span span("decoder"); // the predictor and joint calls of a batch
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

    // Each round: one predictor graph for the utterances whose last token was not blank,
    // then one joint graph for the next frames of every unfinished utterance. With an
    // utterance's predictor output fixed, the joint of its frames is independent: the
    // search walks them, blank by blank, until a token. A token changes the predictor, so
    // the utterance's next round starts where the token left it.
    std::vector<Item *>  stale;
    std::vector<size_t>  active;
    std::vector<int>     counts;
    std::vector<float>   frames, pred;
    std::vector<int32_t> tokens, durations;
    for (;;) {
        stale.clear();
        active.clear();
        for (size_t i = 0; i < work.size(); ++i) {
            if (work[i].at.t >= n_frames[i]) continue;
            active.push_back(i);
            if (!work[i].pred_valid) stale.push_back(&work[i]);
        }
        if (active.empty()) break;
        if (!stale.empty()) {
            predict(stale);
            for (Item * it : stale) it->pred_valid = true;
        }

        frames.clear();
        pred.clear();
        counts.clear();
        for (const size_t i : active) {
            const Item & it = work[i];
            const int count = std::min(kWindow, n_frames[i] - it.at.t);
            frames.insert(frames.end(), enc[i] + size_t(it.at.t) * J, enc[i] + size_t(it.at.t + count) * J);
            for (int k = 0; k < count; ++k) pred.insert(pred.end(), it.pred.begin(), it.pred.end());
            counts.push_back(count);
        }
        joint_argmax(frames, pred, int(frames.size() / J), tokens, durations);

        size_t col = 0; // the utterance's first column
        for (size_t a = 0; a < active.size(); ++a) {
            Item &    it    = work[active[a]];
            const int first = it.at.t;
            while (it.at.t - first < counts[a]) {
                const size_t  k     = col + size_t(it.at.t - first);
                const int32_t token = tokens[k];
                if (!tdt_step(it.at, token, p.durations[size_t(durations[k])], blank, int(p.max_symbols))) continue;
                found[active[a]].push_back(token);
                it.prev = token;
                it.state.swap(it.next); // commit the state the prediction from `prev` produced
                it.pred_valid = false;
                break;
            }
            col += size_t(counts[a]);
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
