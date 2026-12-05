#pragma once

// Nemotron 3.5 ASR internals, shared by the files of this folder:
//   nemotron_asr.cpp  hparams, weights, pipeline, stage runner (glue)
//   encoder.cpp       cache-aware FastConformer
//   decoder.cpp       RNNT predictor + joint, greedy decode, detokenize

#include <vwedjat/model_runner.hpp>

#include <ggml.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vwedjat {

class WeightLoader;

namespace nemotron_asr {

struct Params {
    // audio front end
    uint32_t sample_rate   = 0;
    uint32_t n_mels        = 0;
    uint32_t n_fft         = 0;
    uint32_t hop_length    = 0;     // samples per mel frame (window_stride * sample_rate)
    uint32_t win_length    = 0;     // samples per STFT window (window_size * sample_rate)
    float    preemph       = 0.0f;
    float    dither        = 0.0f;

    // encoder
    uint32_t n_layer       = 0;
    uint32_t n_embd        = 0;     // d_model
    uint32_t n_head        = 0;
    uint32_t n_ff          = 0;     // d_ff
    uint32_t conv_kernel   = 0;     // depthwise conv of the conformer conv module
    uint32_t subsampling   = 1;
    uint32_t sub_channels  = 0;     // channels of the subsampling convs
    uint32_t pos_emb_max   = 0;     // relative positions: 2 * pos_emb_max - 1
    uint32_t left_context  = 0;     // encoder frames of attention cache
    uint32_t right_context = 0;     // encoder frames of lookahead

    // RNNT decoder
    uint32_t vocab_size    = 0;     // text pieces + blank
    uint32_t blank_id      = 0;
    uint32_t pred_embd     = 0;
    uint32_t pred_hidden   = 0;
    uint32_t pred_layers   = 0;
    uint32_t joint_dim     = 0;
    uint32_t max_symbols   = 0;     // per encoder frame
    uint32_t n_prompts     = 0;     // language prompts

    // mel frames per streaming step: (right context + 1) encoder frames
    int64_t chunk_frames() const { return int64_t(right_context + 1) * subsampling; }
    // the same in PCM samples, the unit of the asr stage
    int64_t chunk_samples() const { return chunk_frames() * hop_length; }
    // mel bins left after the subsampling convs (stride 2 each, causal padding)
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
    ggml_tensor * pw1, * dw, * pw2;                                   // pointwise (GLU), depthwise (causal), pointwise
    ggml_tensor * dw_norm_w, * dw_norm_b;                             // "conv.batch_norm" in the file, but a LayerNorm
    ggml_tensor * ff2_norm_w, * ff2_norm_b, * ff2_up, * ff2_down;     // feed-forward 2
    ggml_tensor * out_norm_w, * out_norm_b;
};

struct EncoderWeights {
    ggml_tensor * sub_conv_w[5] = {}, * sub_conv_b[5] = {};           // pre_encode.conv.{0,2,3,5,6}
    ggml_tensor * sub_out_w = nullptr, * sub_out_b = nullptr;
    ggml_tensor * pos_emb   = nullptr;                                // [n_embd, 2 * pos_emb_max - 1]
    std::vector<ConformerLayer> layers;

    static EncoderWeights declare(WeightLoader & ld, const Params & p);
};

struct DecoderWeights {
    ggml_tensor * embed = nullptr;                                    // [pred_embd, vocab_size]
    struct Lstm { ggml_tensor * w_ih, * w_hh, * b_ih, * b_hh; };      // gates i, f, g, o
    std::vector<Lstm> lstm;
    ggml_tensor * joint_enc_w = nullptr, * joint_enc_b = nullptr;     // encoder frame -> joint
    ggml_tensor * joint_pred_w = nullptr, * joint_pred_b = nullptr;   // predictor state -> joint
    ggml_tensor * joint_out_w = nullptr, * joint_out_b = nullptr;     // joint -> vocab logits
    ggml_tensor * prompt_w[2] = {}, * prompt_b[2] = {};               // language prompt fusion MLP

    static DecoderWeights declare(WeightLoader & ld, const Params & p);
};

// Everything the runners share, owned by the model.
struct Shared {
    Params                   p;
    EncoderWeights           enc;
    DecoderWeights           dec;
    std::vector<float>       mel_fb;       // [n_fft / 2 + 1, n_mels], on the CPU
    std::vector<std::string> vocab;        // SentencePiece pieces, without blank
    std::vector<std::string> prompts;      // language of each prompt id
};

// Cache-aware FastConformer: one chunk per item, attention / conv caches per slot.
class Encoder {
public:
    explicit Encoder(const Shared & s);

    // inputs[i].pcm: the new samples of item i. TODO: return encoder frames per item
    void forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs);

    void reset_slot(int slot); // a new stream starts in this slot

private:
    const Shared & s_;
    // TODO: cache pool [max_slots x n_layer x ...]
};

// RNNT predictor + joint, greedy decode over the encoder frames of each item.
class Decoder {
public:
    explicit Decoder(const Shared & s);

    // text tokens emitted for each item
    std::vector<std::vector<int32_t>> greedy(const ScheduleBatch & batch);

    // tokens -> text, SentencePiece style ("▁" starts a word)
    std::string detokenize(const std::vector<int32_t> & tokens) const;

    void reset_slot(int slot);

private:
    const Shared & s_;
    // TODO: predictor state per slot
};

} // namespace nemotron_asr
} // namespace vwedjat
