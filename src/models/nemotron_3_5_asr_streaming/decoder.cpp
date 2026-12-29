// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// RNNT decoder. Predictor: LSTM over the emitted tokens (blank at the start). Joint:
// relu(joint.enc(frame) + joint.pred(predictor)) -> logits. Greedy: per encoder frame,
// emit tokens until blank or max_symbols_per_step. The encoder already applied
// joint.enc. The predictor state only advances on a non-blank token. Several slots
// decode together: each predictor and joint graph holds every slot that needs it.

#include "models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace vwedjat::nemotron_3_5_asr_streaming {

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
    w.joint_out_w  = ml.require("joint.joint_net.2.weight", {j, v});
    w.joint_out_b  = ml.require("joint.joint_net.2.bias", {v});

    // language prompts: [encoder frame ; one-hot prompt] -> hidden (no hparam gives its size) -> n_embd
    if (p.n_prompts > 0) {
        w.prompt_w[0] = ml.require("prompt_kernel.0.weight", {p.n_embd + p.n_prompts, -1});
        const int64_t mid = w.prompt_w[0]->ne[1];
        w.prompt_b[0] = ml.require("prompt_kernel.0.bias", {mid});
        w.prompt_w[1] = ml.require("prompt_kernel.2.weight", {mid, p.n_embd});
        w.prompt_b[1] = ml.require("prompt_kernel.2.bias", {p.n_embd});
    }
    return w;
}

namespace {

// SentencePiece word-boundary marker U+2581 ("▁")
bool starts_word(const std::string & piece) {
    return piece.size() >= 3 && uint8_t(piece[0]) == 0xE2 && uint8_t(piece[1]) == 0x96 && uint8_t(piece[2]) == 0x81;
}

std::string piece_text(const std::string & piece) {
    return starts_word(piece) ? piece.substr(3) : piece;
}

bool is_sentence_end(const std::string & piece) {
    const std::string t = piece_text(piece);
    return t == "." || t == "?" || t == "!" || t == "\xE0\xA5\xA4" || t == "\xE0\xA5\xA5";
}

// detachable sentence punctuation only: quotes, signs and brackets can be word content
bool is_punctuation(const std::string & piece) {
    const std::string t = piece_text(piece);
    if (t.empty()) return false;
    if (t.size() <= 3 && t.find_first_not_of(".,!?;:") == std::string::npos) return true;
    return t == "\xE0\xA5\xA4" || t == "\xE0\xA5\xA5" || t == "\xE3\x80\x82" || t == "\xE3\x80\x81" ||
           t == "\xEF\xBC\x81" || t == "\xEF\xBC\x9F" || t == "\xEF\xBC\x8C" || t == "\xD8\x8C" ||
           t == "\xD8\x9F";
}

bool is_alnum(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

// "<en>", "<en-US>", "<yue-HK>": the language tags the model emits
bool is_language_tag(const std::string & piece) {
    const std::string t = piece_text(piece);
    if (t.size() < 4 || t.front() != '<' || t.back() != '>') return false;
    const std::string body = t.substr(1, t.size() - 2);
    const size_t dash = body.find('-');
    const std::string lang = body.substr(0, dash);
    if (lang.size() < 2 || lang.size() > 3) return false;
    for (char c : lang) if (!is_alnum(c) || (c >= '0' && c <= '9')) return false;
    if (dash == std::string::npos) return true;
    const std::string region = body.substr(dash + 1);
    if (region.size() < 2 || region.size() > 4) return false;
    for (char c : region) if (!is_alnum(c)) return false;
    return true;
}

} // namespace

// GraphRunner keys: the predictor by its batch, the joint network by its frames
constexpr uint64_t kPredictorKey = 0, kJointKey = uint64_t(1) << 32;

Decoder::Decoder(const Shared & s, GraphRunner & gr, int max_slots) : s_(s), gr_(gr), slots_(size_t(max_slots)) {
    for (int i = 0; i < max_slots; ++i) reset_slot(i);
}

void Decoder::reset_slot(int slot) {
    Slot & st = slots_.at(size_t(slot));
    st = Slot{};
    st.state.assign(size_t(2) * s_.p.pred_hidden * s_.p.pred_layers, 0.0f);
    st.prev = int32_t(s_.p.blank_id);
}

// One LSTM step for each slot, on its prev from its state; the results go to its
// next / pred. B is the batch: one column per slot.
void Decoder::predict(const std::vector<Slot *> & slots) {
    metrics::Span span("predictor");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t H = p.pred_hidden, n = int64_t(slots.size()), n_state = 2 * H * p.pred_layers;
    const int64_t B = batch_shape(n, int64_t(slots_.size())); // the columns past n are ignored

    // The batch changes from step to step: a graph per shape, built and allocated once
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
        auto rows = [&](ggml_tensor * t, int64_t first) {
            return ggml_cont(ctx, ggml_view_2d(ctx, t, H, B, t->nb[1], size_t(first) * es));
        };
        ggml_tensor * x = ggml_get_rows(ctx, w.embed, tok); // [pred_embd, B]
        std::vector<ggml_tensor *> outs;
        for (uint32_t l = 0; l < p.pred_layers; ++l) {
            ggml_tensor * h_prev = rows(state, int64_t(2 * l) * H);
            ggml_tensor * c_prev = rows(state, int64_t(2 * l + 1) * H);
            ggml_tensor * ih = ggml_add(ctx, ggml_mul_mat(ctx, w.lstm[l].w_ih, x), w.lstm[l].b_ih);
            ggml_tensor * hh = ggml_add(ctx, ggml_mul_mat(ctx, w.lstm[l].w_hh, h_prev), w.lstm[l].b_hh);
            ggml_tensor * gates = ggml_add(ctx, ih, hh); // [4H, B]: i, f, g, o
            ggml_tensor * ig = ggml_sigmoid(ctx, rows(gates, 0));
            ggml_tensor * fg = ggml_sigmoid(ctx, rows(gates, H));
            ggml_tensor * gg = ggml_tanh(ctx, rows(gates, 2 * H));
            ggml_tensor * og = ggml_sigmoid(ctx, rows(gates, 3 * H));
            ggml_tensor * c  = ggml_add(ctx, ggml_mul(ctx, fg, c_prev), ggml_mul(ctx, ig, gg));
            ggml_tensor * h  = ggml_mul(ctx, og, ggml_tanh(ctx, c));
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
    ggml_cgraph * gf = graph.gf;
    ggml_tensor * tok = graph.tok, * state = graph.state, * pred = graph.pred;
    const std::vector<ggml_tensor *> & outs = graph.outs;

    std::vector<int32_t> toks(static_cast<size_t>(B), int32_t(p.blank_id));
    for (int64_t b = 0; b < n; ++b) {
        const Slot & st = *slots[size_t(b)];
        toks[size_t(b)] = st.prev;
        ggml_backend_tensor_set(state, st.state.data(), size_t(b * n_state) * es, size_t(n_state) * es);
    }
    ggml_backend_tensor_set(tok, toks.data(), 0, ggml_nbytes(tok));
    gr_.compute(gf);

    std::vector<float> buf(size_t(std::max<int64_t>(H, p.joint_dim) * n));
    for (Slot * st : slots) st->next.resize(size_t(n_state));
    for (size_t i = 0; i < outs.size(); ++i) {
        ggml_backend_tensor_get(outs[i], buf.data(), 0, size_t(H * n) * es);
        for (int64_t b = 0; b < n; ++b) {
            std::copy_n(buf.begin() + b * H, H, slots[size_t(b)]->next.begin() + std::ptrdiff_t(i) * H);
        }
    }
    ggml_backend_tensor_get(pred, buf.data(), 0, size_t(p.joint_dim * n) * es);
    for (int64_t b = 0; b < n; ++b) {
        slots[size_t(b)]->pred.assign(buf.begin() + b * p.joint_dim, buf.begin() + (b + 1) * p.joint_dim);
    }
}

// argmax token of each of n encoder frames, column i against the predictor output in
// column i of `pred`
void Decoder::joint_argmax(const float * enc, const float * pred, int n, int32_t * ids) {
    metrics::Span span("joint");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;

    const int      m   = int(batch_shape(n, int64_t(slots_.size()) * p.chunk_enc())); // the columns past n are ignored
    const uint64_t key = kJointKey + uint64_t(m);
    JointGraph & graph = joint_graphs_[m];
    if (!graph.gf || graph.generation != gr_.generation(key)) {
        ggml_context * ctx = gr_.begin(key, 64);
        ggml_tensor * e = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.joint_dim, m);
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.joint_dim, m);
        ggml_set_input(e);
        ggml_set_input(g);
        ggml_tensor * act    = ggml_relu(ctx, ggml_add(ctx, e, g));
        ggml_tensor * logits = ggml_add(ctx, ggml_mul_mat(ctx, w.joint_out_w, act), w.joint_out_b); // [vocab, m]
        ggml_tensor * best   = ggml_argmax(ctx, logits);
        ggml_set_output(best);
        ggml_cgraph * gf = gr_.graph(best);
        gr_.alloc(gf);
        graph = {gr_.generation(key), gf, e, g, best};
    }
    ggml_cgraph * gf = graph.gf;
    ggml_tensor * e = graph.e, * g = graph.g, * best = graph.best;
    const size_t bytes = size_t(p.joint_dim) * size_t(n) * sizeof(float);
    ggml_backend_tensor_set(e, enc, 0, bytes);
    ggml_backend_tensor_set(g, pred, 0, bytes);
    gr_.compute(gf);
    ggml_backend_tensor_get(best, ids, 0, size_t(n) * sizeof(int32_t));
}

// Whether an emitted token is shown (the predictor takes it either way): no
// punctuation before the first word, no punctuation right after punctuation.
bool Decoder::show(Slot & st, int32_t token) const {
    const bool valid = token >= 0 && size_t(token) < s_.vocab.size();
    const std::string piece = valid ? s_.vocab[size_t(token)] : std::string();
    const std::string text  = piece_text(piece);
    const bool punct   = is_punctuation(piece);
    const bool blank   = text.find_first_not_of(" \t\r\n") == std::string::npos;
    const bool special = !text.empty() && text.front() == '<' && text.back() == '>';
    if (!blank && !punct && !special) {
        st.has_content = true;
        st.last_punct  = false;
    }
    if (punct) {
        if (!st.has_content || st.last_punct) return false;
        st.last_punct = true;
    }
    return true;
}

std::vector<std::vector<int32_t>> Decoder::greedy(const std::vector<DecoderInput> & items, int n_frames) {
    metrics::Span span("decoder"); // predictor + joint calls of one chunk of each item
    const Params & p = s_.p;
    const int32_t blank = int32_t(p.blank_id);
    const size_t  J = p.joint_dim;

    struct Item {
        Slot * st;
        int    t = 0, symbols = 0; // frame reached, tokens emitted at it
    };
    std::vector<Item> work;
    std::vector<bool> taken(slots_.size(), false);
    for (const DecoderInput & item : items) {
        if (item.slot < 0 || size_t(item.slot) >= slots_.size()) {
            throw std::logic_error("nemotron-3.5-asr-streaming: slot " + std::to_string(item.slot) + " outside the decoder's " +
                                     std::to_string(slots_.size()) + " slots");
        }
        if (taken[size_t(item.slot)]) {
            throw std::logic_error("nemotron-3.5-asr-streaming: slot " + std::to_string(item.slot) + " is in the decoder batch twice");
        }
        taken[size_t(item.slot)] = true;
        work.push_back({&slots_[size_t(item.slot)]});
    }
    std::vector<std::vector<int32_t>> shown(items.size());

    // Each round: one predictor graph for the items whose last token was not blank, then
    // one joint graph for the frames every unfinished item has left. With an item's
    // predictor output fixed, the joint of its remaining frames is independent: all are
    // evaluated and the leading blanks skipped. A non-blank changes the predictor, so
    // the item's next round starts at that frame.
    std::vector<Slot *>  stale;
    std::vector<size_t>  active;
    std::vector<float>   enc, pred;
    std::vector<int32_t> ids;
    for (;;) {
        stale.clear();
        active.clear();
        for (size_t i = 0; i < work.size(); ++i) {
            if (work[i].t >= n_frames) continue;
            active.push_back(i);
            if (!work[i].st->pred_valid) stale.push_back(work[i].st);
        }
        if (active.empty()) break;
        if (!stale.empty()) {
            predict(stale);
            for (Slot * st : stale) st->pred_valid = true;
        }

        enc.clear();
        pred.clear();
        for (const size_t i : active) {
            const Item & it = work[i];
            enc.insert(enc.end(), items[i].enc + size_t(it.t) * J, items[i].enc + size_t(n_frames) * J);
            for (int t = it.t; t < n_frames; ++t) pred.insert(pred.end(), it.st->pred.begin(), it.st->pred.end());
        }
        const int n = int(enc.size() / J);
        ids.resize(size_t(n));
        joint_argmax(enc.data(), pred.data(), n, ids.data());

        size_t col = 0; // the item's first column
        for (const size_t i : active) {
            Item & it = work[i];
            Slot & st = *it.st;
            const int remaining = n_frames - it.t;
            int first = -1;
            for (int k = 0; k < remaining; ++k) {
                if (ids[col + size_t(k)] != blank) { first = k; break; }
            }
            col += size_t(remaining);
            if (first < 0) { // blank to the end of the chunk
                it.t = n_frames;
                continue;
            }

            if (first > 0) it.symbols = 0;
            it.t += first;
            const int32_t token = ids[col - size_t(remaining) + size_t(first)];
            if (show(st, token)) shown[i].push_back(token);

            st.prev = token;
            st.state.swap(st.next); // commit the state the prediction from `prev` produced
            st.pred_valid = false;
            if (++it.symbols >= int(p.max_symbols)) {
                ++it.t;
                it.symbols = 0;
            }
        }
    }
    return shown;
}

std::string Decoder::detokenize(int slot, const std::vector<int32_t> & tokens) {
    Slot & st = slots_.at(size_t(slot));
    std::string out;
    // A space is written only before the next character: no leading or trailing
    // space, one space where a dropped language tag leaves two.
    auto put = [&](char c) {
        if (c == ' ') {
            st.space = st.has_text;
            return;
        }
        if (st.space) out.push_back(' ');
        st.space    = false;
        st.has_text = true;
        out.push_back(c);
    };
    for (int32_t id : tokens) {
        if (id < 0 || size_t(id) >= s_.vocab.size()) continue;
        const std::string & piece = s_.vocab[size_t(id)];
        if (is_language_tag(piece)) continue;
        for (size_t i = 0; i < piece.size();) {
            if (i + 2 < piece.size() && uint8_t(piece[i]) == 0xE2 && uint8_t(piece[i + 1]) == 0x96 &&
                uint8_t(piece[i + 2]) == 0x81) {
                // "▁." still attaches to the previous word
                if (i != 0 || !is_sentence_end(piece)) put(' ');
                i += 3;
            } else {
                put(piece[i++]);
            }
        }
    }
    return out;
}

} // namespace vwedjat::nemotron_3_5_asr_streaming
