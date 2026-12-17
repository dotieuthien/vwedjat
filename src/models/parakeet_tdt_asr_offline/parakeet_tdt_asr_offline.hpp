// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Parakeet TDT (offline FastConformer + token-and-duration transducer) internals, shared
// by the files of this folder:
//   parakeet_tdt_asr_offline.cpp  hparams, weights, pipeline, stage runners
//   encoder.cpp                   FastConformer over whole utterances, a batch padded to its longest
//   decoder.cpp                   LSTM predictor + joint network, TDT greedy search, detokenize
// The log-mel front end, the relative positions and the LSTM cell are in src/layers/.

#pragma once

#include <vwedjat/model_runner.hpp>

#include "core/model_loader.hpp"
#include "layers/log_mel.hpp"
#include "layers/lstm.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

class GraphRunner;

namespace parakeet_tdt_asr_offline {

// transformers' tensor names -> the GGUF (NeMo) names the model declares
const std::vector<ModelLoader::NameRule> & hf_tensor_names();

struct Params {
    // audio front end
    uint32_t sample_rate    = 0;
    uint32_t n_mels         = 0;
    uint32_t n_fft          = 0;
    uint32_t hop_length     = 0;     // samples per mel frame
    uint32_t win_length     = 0;     // samples per STFT window
    float    preemph        = 0.0f;
    float    log_zero_guard = 0.0f;  // log(mel + guard)
    bool     hann_periodic  = false;

    // encoder
    uint32_t n_layer        = 0;
    uint32_t n_embd         = 0;     // d_model
    uint32_t n_head         = 0;
    uint32_t n_ff           = 0;     // d_ff
    uint32_t conv_kernel    = 0;     // depthwise conv of the conformer conv module
    uint32_t subsampling    = 1;
    uint32_t sub_channels   = 0;     // channels of the subsampling convs
    uint32_t pos_emb_max    = 0;     // the longest utterance, in encoder frames
    bool     xscaling       = false; // scale the subsampled input by sqrt(d_model)

    // TDT decoder
    uint32_t vocab_size     = 0;     // text pieces + blank
    uint32_t blank_id       = 0;
    uint32_t pred_embd      = 0;
    uint32_t pred_hidden    = 0;
    uint32_t pred_layers    = 0;
    uint32_t joint_dim      = 0;
    uint32_t max_symbols    = 0;     // tokens of duration 0 in a row at one frame
    std::vector<int32_t> durations;  // frames a prediction can skip: the joint network's second head picks one

    // what a stride-2 subsampling conv (kernel 3, padding 1) leaves of n frames or mel bins
    static int64_t halved(int64_t n) { return n > 0 ? (n - 1) / 2 + 1 : 0; }
    // encoder frames of n mel frames
    int64_t enc_frames(int64_t n_mel_frames) const;
    // mel bins left after the subsampling convs: 128 -> 64 -> 32 -> 16
    int64_t sub_bins() const;
};

//
// weights (pointers into the model's vwedjat::Weights; null when loaded without weights)
//

struct ConformerLayer {
    ggml_tensor * ff1_norm_w, * ff1_norm_b, * ff1_up, * ff1_down;     // macaron feed-forward 1
    ggml_tensor * att_norm_w, * att_norm_b;
    ggml_tensor * q, * k, * v, * out, * pos;                          // rel-pos MHSA, no biases
    ggml_tensor * pos_bias_u, * pos_bias_v;                           // [head_dim, n_head]
    ggml_tensor * conv_norm_w, * conv_norm_b;
    ggml_tensor * pw1, * dw, * pw2;                                   // pointwise (GLU), depthwise, pointwise
    ggml_tensor * bn_scale, * bn_shift;                               // the BatchNorm after the depthwise conv, folded
    ggml_tensor * ff2_norm_w, * ff2_norm_b, * ff2_up, * ff2_down;     // feed-forward 2
    ggml_tensor * out_norm_w, * out_norm_b;
};

struct EncoderWeights {
    ggml_tensor * sub_conv_w[5] = {}, * sub_conv_b[5] = {};           // pre_encode.conv.{0,2,3,5,6}
    ggml_tensor * sub_out_w = nullptr, * sub_out_b = nullptr;
    ggml_tensor * pos_emb   = nullptr;                                // [n_embd, 2 * pos_emb_max - 1]
    std::vector<ConformerLayer> layers;

    static EncoderWeights declare(ModelLoader & ml, const Params & p);
};

struct DecoderWeights {
    ggml_tensor * embed = nullptr;                                    // [pred_embd, vocab_size]
    std::vector<layers::LstmWeights> lstm;
    ggml_tensor * joint_enc_w = nullptr, * joint_enc_b = nullptr;     // encoder frame -> joint
    ggml_tensor * joint_pred_w = nullptr, * joint_pred_b = nullptr;   // predictor state -> joint
    ggml_tensor * joint_out_w = nullptr, * joint_out_b = nullptr;     // joint -> token logits, then duration logits

    static DecoderWeights declare(ModelLoader & ml, const Params & p);
};

// Everything the runners share, owned by the model. Read-only once loaded.
struct Shared {
    Params                   p;
    ggml_backend_dev_t       device = nullptr; // where the weights are; null without weights
    EncoderWeights           enc;
    DecoderWeights           dec;
    std::vector<float>       mel_fb;           // [n_fft / 2 + 1, n_mels], on the CPU
    std::vector<std::string> vocab;            // SentencePiece pieces, without blank
};

// Fills `s` from a checkpoint: the hparams, and with a device the weights on it, the
// filterbank and the vocab. Refuses the variants the code does not implement. `weights`
// owns the tensors.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

// Each mel bin of an utterance to zero mean and unit variance over its frames, as NeMo's
// normalize = per_feature: (x - mean) / (std + 1e-5), the variance over n - 1. mel: n
// frames of n_mels floats, n >= 2.
void normalize_per_feature(std::vector<float> & mel, int64_t n_mels);

// The front end for a whole utterance: log-mel frames, normalized per mel bin.
class Features {
public:
    explicit Features(const Shared & s);

    // pcm.size() / hop_length frames of n_mels floats in `mel`, as the reference counts the
    // frames of an utterance; empty when that is less than 2 frames. Returns the number of frames.
    int64_t compute(const std::vector<float> & pcm, std::vector<float> & mel) const;

private:
    const Params & p_;
    layers::LogMel log_mel_;
};

// FastConformer over whole utterances, several in one graph.
class Encoder {
public:
    Encoder(const Shared & s, GraphRunner & gr);

    // mel[i]: the normalized mel frames of utterance i, at least one. out[i]: its
    // enc_frames() joint-projected frames of joint_dim floats. An utterance gives what it
    // gives alone, up to rounding: the batch is padded to its longest, and masks keep the
    // padding out of the convolutions and the attention.
    void forward(const std::vector<const std::vector<float> *> & mel, std::vector<std::vector<float>> & out);

private:
    const Shared & s_;
    GraphRunner &  gr_;
};

// Where the TDT search of an utterance stands.
struct TdtCursor {
    int t       = 0; // encoder frame
    int symbols = 0; // tokens emitted at this frame without moving
};

// One prediction of the joint network at the cursor's frame: `token` and the frames it
// spans. Moves the cursor and returns whether the token is emitted (it is not blank): a
// blank moves on by its duration, at least one frame; a token by its duration, and after
// max_symbols tokens of duration 0 at a frame by one frame.
bool tdt_step(TdtCursor & c, int32_t token, int32_t duration, int32_t blank, int max_symbols);

// TDT greedy search of whole utterances, several at once: each predictor and joint graph
// holds every utterance that needs it.
class Decoder {
public:
    Decoder(const Shared & s, GraphRunner & gr);

    // the tokens of each utterance i: n_frames[i] encoder frames of joint_dim floats at enc[i]
    std::vector<std::vector<int32_t>> greedy(const std::vector<const float *> & enc, const std::vector<int> & n_frames);

    // tokens -> text, SentencePiece style ("▁" starts a word), without the control tokens
    // ("<unk>", "<pad>", "<|...|>")
    std::string detokenize(const std::vector<int32_t> & tokens) const;

private:
    struct Item {
        std::vector<float> state, next; // [h, c] per LSTM layer: committed, after the last prediction
        std::vector<float> pred;        // joint.pred of the last prediction
        int32_t            prev       = 0;     // last emitted token (blank at the start)
        bool               pred_valid = false; // `pred` / `next` were computed from `prev` and `state`
        TdtCursor          at;
    };
    void predict(const std::vector<Item *> & items);
    void joint_argmax(const std::vector<float> & enc, const std::vector<float> & pred, int n, std::vector<int32_t> & tokens,
                      std::vector<int32_t> & durations);

    struct PredictorGraph {
        uint64_t                   generation = 0;
        ggml_cgraph *              gf = nullptr;
        ggml_tensor *              tok = nullptr, * state = nullptr, * pred = nullptr;
        std::vector<ggml_tensor *> outs;
    };
    struct JointGraph {
        uint64_t      generation = 0;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * e = nullptr, * g = nullptr, * token = nullptr, * duration = nullptr;
    };

    const Shared & s_;
    GraphRunner &  gr_;
    std::map<int64_t, PredictorGraph> predictor_graphs_; // by batch size
    std::map<int, JointGraph>         joint_graphs_;     // by number of frames
};

} // namespace parakeet_tdt_asr_offline
} // namespace vwedjat
