// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// NeMo's RNNT head, for the models built on it: LSTM predictor, joint network, greedy
// decode. The tensors keep NeMo's names ("decoder.prediction.*", "joint.*"); a model whose
// checkpoint spells them differently renames them (ModelLoader::rename).

#pragma once

#include "core/model_loader.hpp"

#include <ggml.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vwedjat {

class GraphRunner;

namespace layers {

struct RnntParams {
    uint32_t n_enc          = 0;     // floats of an encoder frame, the input of joint.enc
    uint32_t vocab_size     = 0;     // text pieces + blank
    uint32_t blank_id       = 0;
    uint32_t pred_embd      = 0;
    uint32_t pred_hidden    = 0;
    uint32_t pred_layers    = 0;
    uint32_t joint_dim      = 0;
    uint32_t max_symbols    = 0;     // per encoder frame
};

// pointers into the model's vwedjat::Weights; null when loaded without weights
struct RnntWeights {
    ggml_tensor * embed = nullptr;                                    // [pred_embd, vocab_size]
    struct Lstm { ggml_tensor * w_ih, * w_hh, * b_ih, * b_hh; };      // gates i, f, g, o
    std::vector<Lstm> lstm;
    ggml_tensor * joint_enc_w = nullptr, * joint_enc_b = nullptr;     // encoder frame -> joint
    ggml_tensor * joint_pred_w = nullptr, * joint_pred_b = nullptr;   // predictor state -> joint
    ggml_tensor * joint_out_w = nullptr, * joint_out_b = nullptr;     // joint -> vocab logits

    static RnntWeights declare(ModelLoader & ml, const RnntParams & p);
};

// One slot's encoder frames for the decoder.
struct RnntInput {
    int           slot = 0;
    const float * enc  = nullptr; // joint-projected encoder frames, joint_dim each
};

// RNNT predictor + joint, greedy decode. Predictor state per slot, on the CPU.
class RnntDecoder {
public:
    // model: the model's name, which starts the error messages. vocab: the text pieces,
    // without blank. `p`, `w` and `vocab` outlive the object.
    RnntDecoder(std::string model, const RnntParams & p, const RnntWeights & w, const std::vector<std::string> & vocab,
                GraphRunner & gr, int max_slots);

    // n_frames encoder frames of each item, at most one item per slot. Returns, per item,
    // the tokens to show. emitted, when given, receives per item every token the search
    // emitted, before the choice of what to show.
    std::vector<std::vector<int32_t>> greedy(const std::vector<RnntInput> & items, int n_frames,
                                             std::vector<std::vector<int32_t>> * emitted = nullptr);

    // tokens -> text, SentencePiece style ("▁" starts a word); language tags dropped,
    // single spaces, none at the start or (so far) the end of the stream
    std::string detokenize(int slot, const std::vector<int32_t> & tokens);

    void reset_slot(int slot);

private:
    struct Slot {
        std::vector<float> state, next;    // [h, c] per LSTM layer: committed, after the last prediction
        std::vector<float> pred;           // joint.pred of the last prediction
        int32_t prev        = 0;           // last emitted token (blank at the start)
        bool    pred_valid  = false;       // `pred` / `next` were computed from `prev` and `state`
        bool    has_content = false;       // a word was shown (punctuation can follow)
        bool    last_punct  = false;       // the last shown token was punctuation
        bool    has_text    = false;       // text was returned
        bool    space       = false;       // a space is due before the next character
    };

    void predict(const std::vector<Slot *> & slots);
    void joint_argmax(const float * enc, const float * pred, int n, int32_t * ids);
    bool show(Slot & st, int32_t token) const;

    struct PredictorGraph {
        uint64_t                   generation = 0;
        ggml_cgraph *              gf = nullptr;
        ggml_tensor *              tok = nullptr, * state = nullptr, * pred = nullptr;
        std::vector<ggml_tensor *> outs;
    };
    struct JointGraph {
        uint64_t      generation = 0;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * e = nullptr, * g = nullptr, * best = nullptr;
    };

    std::string                      model_;
    const RnntParams &               p_;
    const RnntWeights &              w_;
    const std::vector<std::string> & vocab_;
    GraphRunner &     gr_;
    std::vector<Slot> slots_;
    std::map<int64_t, PredictorGraph> predictor_graphs_; // by batch size
    std::map<int, JointGraph>         joint_graphs_;     // by number of frames
};

} // namespace layers
} // namespace vwedjat
