// SPDX-License-Identifier: Apache-2.0
//
// Cohere Transcribe 2 (a conformer encoder with rotary positions and an autoregressive
// Transformer decoder that attends to it) internals, shared by the files of this folder:
//   cohere_transcribe_2_asr_offline.cpp  hparams, weights, pipeline, stage runners
//   encoder.cpp                          conformer over whole utterances, a batch padded to its longest
//   decoder.cpp                          Transformer decoder with a key/value cache, greedy search, detokenize
// The log-mel front end is in src/layers/.

#pragma once

#include <vwedjat/model_runner.hpp>

#include "core/model_loader.hpp"
#include "layers/log_mel.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

class GraphRunner;

namespace cohere_transcribe_2_asr_offline {

struct Params {
    // audio front end
    uint32_t sample_rate    = 0;
    uint32_t n_mels         = 0;
    uint32_t n_fft          = 0;
    uint32_t hop_length     = 0;     // samples per mel frame
    uint32_t win_length     = 0;     // samples per STFT window
    float    preemph        = 0.0f;

    // encoder
    uint32_t n_layer        = 0;
    uint32_t n_embd         = 0;
    uint32_t n_head         = 0;
    uint32_t n_ff           = 0;
    uint32_t conv_kernel    = 0;     // depthwise conv of the conformer conv module
    uint32_t subsampling    = 1;
    uint32_t sub_channels   = 0;     // channels of the subsampling convs
    float    rope_theta     = 0.0f;
    float    rms_eps        = 0.0f;
    uint32_t max_mel_frames = 0;     // the longest utterance the model takes

    // decoder
    uint32_t vocab_size     = 0;
    uint32_t dec_layer      = 0;
    uint32_t dec_embd       = 0;
    uint32_t dec_head       = 0;     // query heads; the cross-attention has as many key/value heads
    uint32_t dec_kv_head    = 0;     // key/value heads of the self-attention, each shared by dec_head / dec_kv_head query heads
    uint32_t dec_head_dim   = 0;
    uint32_t dec_ff         = 0;
    float    dec_rope_theta = 0.0f;
    float    dec_rms_eps    = 0.0f;
    uint32_t max_length     = 0;     // tokens of a transcript, the prompt included
    int32_t  eos_id         = 0;
    int32_t  start_id       = 0;     // the decoder's first token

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

// down(silu(gate x) * (up x)). The encoder's has biases and its gate and up projections as
// one, [in, 2 * ff], the gate's rows first; the decoder's has them apart and no bias.
struct FeedForward {
    ggml_tensor * gate_up_w, * gate_up_b;
    ggml_tensor * gate_w, * up_w;
    ggml_tensor * down_w, * down_b;
};

struct ConformerLayer {
    ggml_tensor * ff1_norm, * att_norm, * conv_norm, * ff2_norm;      // RMSNorm weights
    FeedForward   ff1, ff2;
    ggml_tensor * qkv, * out, * out_b;                                // self-attention: [n_embd, 3 * n_embd], the query's rows, the key's,
                                                                      // the value's; only its output has a bias
    ggml_tensor * qk_norm;                                            // [head_dim, 2 * n_head]: RMSNorm of each head's query, then key
    ggml_tensor * pw1, * pw1_b, * dw, * pw2, * pw2_b;                 // pointwise (GLU), depthwise, pointwise. dw is
                                                                      // [n_embd, 1, kernel, 1]: channels innermost
    ggml_tensor * bn_shift;                                           // the depthwise conv's bias and the BatchNorm's shift; its scale is in dw
};

struct EncoderWeights {
    // Subsampling, for activations laid out channels innermost:
    ggml_tensor * sub_first = nullptr;                                // [3, 3, 2, c]: conv.0, and its bias as the centre tap of a second input channel
    ggml_tensor * sub_dw[2] = {};                                     // [c, 1, 3, 3]: conv.2 and conv.5 (depthwise), taps by channel
    ggml_tensor * sub_pw[2] = {}, * sub_pw_b[2] = {};                 // [c, c] and [c]: conv.3 and conv.6 (pointwise); the bias includes the depthwise conv's
    ggml_tensor * sub_out_w = nullptr, * sub_out_b = nullptr;         // [c * bins, n_embd], inputs ordered bin by bin
    std::vector<ConformerLayer> layers;
    ggml_tensor * final_norm = nullptr;
    ggml_tensor * bridge     = nullptr;                               // [n_embd, dec_embd]: encoder frame -> what the decoder attends to

    static EncoderWeights declare(ModelLoader & ml, const Params & p);
    // once the weights are loaded: the half steps of the feed-forwards into their weights
    void fold_half_steps();
};

struct DecoderLayer {
    ggml_tensor * self_norm, * cross_norm, * ff_norm;
    // causal self-attention, grouped key/value heads: qkv is [dec_embd, (dec_head + 2 * dec_kv_head) * head_dim], the
    // query's rows, the key's, the value's; qk_norm [head_dim, dec_head + dec_kv_head] the RMSNorm of each query, then key head
    ggml_tensor * qkv, * out, * qk_norm;
    ggml_tensor * cq, * ck, * cv, * cout, * cq_norm, * ck_norm;       // cross-attention over the encoder frames
    FeedForward   ff;
};

struct DecoderWeights {
    ggml_tensor * embed      = nullptr;                               // [dec_embd, vocab_size]; also the output projection
    std::vector<DecoderLayer> layers;
    ggml_tensor * final_norm = nullptr;

    static DecoderWeights declare(ModelLoader & ml, const Params & p);
};

// Everything the runners share, owned by the model. Read-only once loaded.
struct Shared {
    Params                   p;
    ggml_backend_dev_t       device = nullptr; // where the weights are; null without weights
    EncoderWeights           enc;
    DecoderWeights           dec;
    std::vector<float>       mel_fb;           // [n_fft / 2 + 1, n_mels], on the CPU
    std::vector<std::string> vocab;            // pieces by token id
    std::vector<int32_t>     prompt;           // the decoder's first tokens, after start_id
};

// Fills `s` from a checkpoint: the hparams, and with a device the weights on it, the
// filterbank and the vocab. Refuses the variants the code does not implement. `weights`
// owns the tensors.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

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

// The conformer over whole utterances, several in one graph.
class Encoder {
public:
    Encoder(const Shared & s, GraphRunner & gr);

    // mel[i]: the normalized mel frames of utterance i, at least one. out[i]: its
    // enc_frames() frames of dec_embd floats, as the decoder attends to them. An utterance
    // gives what it gives alone, up to rounding: the batch is padded to its longest, and
    // masks keep the padding out of the convolutions and the attention.
    void forward(const std::vector<const std::vector<float> *> & mel, std::vector<std::vector<float>> & out);

private:
    const Shared & s_;
    GraphRunner &  gr_;
};

// The greedy search of the requests being transcribed, each in a slot: a step runs one
// token of every one of them through the decoder, which reads the keys and values of a
// slot's earlier tokens and of its encoder frames from a cache on the device.
class Decoder {
public:
    Decoder(const Shared & s, GraphRunner & gr, int max_slots);
    ~Decoder();
    Decoder(const Decoder &) = delete;
    Decoder & operator=(const Decoder &) = delete;

    // A request starts in `slot`, whatever the slot held: n_frames encoder frames of
    // dec_embd floats at enc. Reads the prompt and gives the transcript's first token.
    // Returns whether the transcript ended there, without a token. Throws
    // std::runtime_error for more frames than the model takes.
    bool join(int slot, const float * enc, int n_frames);

    // One token of each of `slots`, which joined and have not ended. Returns for each
    // whether its transcript ended with this step: at the end token, or at max_length. A
    // slot left out of a step stands still. The step computes every slot up to the highest
    // of `slots`: use the low ones.
    std::vector<bool> step(const std::vector<int> & slots);

    // the slot's transcript is given up: its request went away before the end
    void leave(int slot);

    // the tokens of a slot's transcript so far, after the prompt and without the end token
    const std::vector<int32_t> & tokens(int slot) const;

    // Whole utterances at once, in slots 0, 1, ...: the tokens of each utterance i, of
    // n_frames[i] encoder frames at enc[i].
    std::vector<std::vector<int32_t>> greedy(const std::vector<const float *> & enc, const std::vector<int> & n_frames);

    // tokens -> text: "▁" starts a word, <0x..> pieces are bytes, and the control tokens
    // ("<unk>", "<pad>", "<|...|>") are left out
    std::string detokenize(const std::vector<int32_t> & tokens) const;

private:
    struct State {
        int64_t                    frames = 0;       // encoder frames a slot holds
        ggml_context *             ctx = nullptr;
        ggml_backend_buffer_t      buf = nullptr;
        std::vector<ggml_tensor *> self_k, self_v;   // [head_dim, max_length, dec_kv_head, slots]: a token is a column
        std::vector<ggml_tensor *> cross_k, cross_v; // [head_dim, frames, dec_head, slots]: a frame is a column
    };
    // Where a slot's transcript stands.
    struct Item {
        bool                 active = false;
        int                  frames = 0; // encoder frames of its utterance
        size_t               fed = 0;    // tokens the decoder has read: the start token, the prompt, then its own
        int32_t              last = 0;   // the token it gave last, which the next step reads
        std::vector<int32_t> tokens;     // its own tokens so far
    };
    // The allocated graph of a step of one shape, kept while generation is the GraphRunner's.
    struct Step {
        uint64_t      generation = 0, used = 0;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * tok = nullptr, * at = nullptr, * pos = nullptr, * seen = nullptr, * heard = nullptr, * best = nullptr;
    };
    void   allocate();
    Step & build(int64_t slots, int64_t tokens, int64_t frames, uint64_t key);

    const Shared &           s_;
    GraphRunner &            gr_;
    const int                n_slots_;
    State                    st_;
    std::vector<Item>        items_;
    std::map<uint64_t, Step> steps_; // by shape
    uint64_t                 calls_ = 0;
};

} // namespace cohere_transcribe_2_asr_offline
} // namespace vwedjat
