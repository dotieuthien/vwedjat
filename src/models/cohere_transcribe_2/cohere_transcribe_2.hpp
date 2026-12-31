// Cohere Transcribe 2, internals shared by the files of this folder:
//   cohere_transcribe_2.cpp  hparams, weights, pipeline, schedulers, stage runners
//   fbank.cpp                log-mel features of a whole utterance (CPU)
//   encoder.cpp              subsampling + conformer + projector over whole utterances, a
//                            batch padded to its longest
//   decoder.cpp              Transformer decoder: cross-attention K/V once per request,
//                            self-attention K/V per slot
//   tokenizer.cpp            the decoder prompt, tokens -> text

#pragma once

#include "core/kv_cache.hpp"
#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat {

class GraphRunner;

namespace cohere_transcribe_2 {

struct Params {
    // log-mel features
    uint32_t sample_rate = 16000;
    uint32_t n_mels      = 0;
    uint32_t n_fft       = 0;
    uint32_t win_length  = 0;
    uint32_t hop_length  = 0;
    float    preemph     = 0.0f;
    float    dither      = 0.0f;
    uint32_t max_clip_s  = 0;    // longest audio the model takes at once

    // encoder
    uint32_t enc_embd = 0, enc_layers = 0, enc_heads = 0, enc_ff = 0, conv_kernel = 0, sub_channels = 0;
    float    enc_eps = 0.0f, enc_rope_base = 0.0f;

    // decoder
    uint32_t vocab_size = 0;
    uint32_t dec_embd = 0, dec_layers = 0, dec_heads = 0, dec_kv_heads = 0, dec_head_dim = 0, dec_ff = 0;
    float    dec_eps = 0.0f, dec_rope_base = 0.0f;
    uint32_t eos_id     = 0;
    uint32_t start_id   = 0;     // decoder_start_token_id
    uint32_t max_length = 0;     // of a decoded sequence, prompt included

    int64_t max_samples() const { return int64_t(max_clip_s) * sample_rate; }
    // mel frames of n_samples, and encoder frames of n mel frames (three convolutions of stride 2)
    int64_t mel_frames(int64_t n_samples) const { return n_samples / int64_t(hop_length); }
    static int64_t encoder_frames(int64_t n) {
        for (int i = 0; i < 3; ++i) n = (n + 1) / 2;
        return n;
    }
    int64_t max_encoder_frames() const { return encoder_frames(mel_frames(max_samples())); }
};

// Weights. The matrices keep the checkpoint's type; the small tensors (biases, norms,
// convolution kernels) are widened to F32, which ggml's element-wise ops and convolutions
// need. One small tensor of every layer is one device tensor with a row per layer.
struct FeedForwardWeights {
    ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr;
};

struct EncoderLayerWeights {
    FeedForwardWeights ff[2];
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr;
    ggml_tensor * pw1 = nullptr, * pw2 = nullptr;
};

struct EncoderWeights {
    ggml_tensor * sub_w[5] = {}, * sub_b[5] = {}; // conv, (depthwise, pointwise) x 2
    ggml_tensor * sub_out_w = nullptr, * sub_out_b = nullptr;
    std::vector<EncoderLayerWeights> layers;
    // [n, layers]
    ggml_tensor * ff_norm[2] = {}, * gate_b[2] = {}, * up_b[2] = {}, * down_b[2] = {};
    ggml_tensor * att_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr, * o_b = nullptr;
    ggml_tensor * conv_norm = nullptr, * pw1_b = nullptr, * pw2_b = nullptr;
    ggml_tensor * dw_w = nullptr, * dw_b = nullptr; // depthwise, the batch norm folded in: [kernel * enc_embd, layers]
    ggml_tensor * out_norm = nullptr;
    ggml_tensor * bridge = nullptr;                 // projector to the decoder's width

    static EncoderWeights declare(ModelLoader & ml, const Params & p);
};

struct DecoderLayerWeights {
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr;     // self-attention, grouped K/V heads
    ggml_tensor * xq = nullptr, * xk = nullptr, * xv = nullptr, * xo = nullptr; // cross-attention
    FeedForwardWeights ff;
};

struct DecoderWeights {
    ggml_tensor * embed = nullptr; // [dec_embd, vocab], also the output projection
    std::vector<DecoderLayerWeights> layers;
    // [n, layers]
    ggml_tensor * self_norm = nullptr, * cross_norm = nullptr, * ff_norm = nullptr;
    ggml_tensor * q_norm = nullptr, * k_norm = nullptr, * xq_norm = nullptr, * xk_norm = nullptr;
    ggml_tensor * out_norm = nullptr;

    static DecoderWeights declare(ModelLoader & ml, const Params & p);
};

struct Shared {
    Params                         p;
    EncoderWeights                 enc;
    DecoderWeights                 dec;
    std::vector<std::string>       vocab;
    std::vector<bool>              special;   // per token: left out of the text
    std::map<std::string, int32_t> token_ids; // of the special tokens
    std::vector<std::string>       languages; // that a prompt can name
    ggml_backend_dev_t             device = nullptr; // null: loaded without weights
};

// The hparams and the tokenizer of `ml` and, with a device, its weights onto it.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

// Tensors of a network's last forward by name, for the tests that compare them with a reference.
using Trace = std::map<std::string, std::vector<float>>;

// The rows of the tensors that hold one of every layer, as views in a graph. A graph built
// here has them before its operations: ggml runs a norm with its scale, or an activation with
// the product after it, as one kernel only where nothing is between them.
class LayerRows {
public:
    explicit LayerRows(ggml_context * ctx) : ctx_(ctx) {}
    ggml_tensor * get(ggml_tensor * t, uint32_t layer);
    void          expand(ggml_cgraph * gf, const std::vector<ggml_tensor *> & outputs) const;

private:
    ggml_context *             ctx_;
    std::vector<ggml_tensor *> views_;
};

// Log-mel features of a whole utterance, normalized over it.
class Fbank {
public:
    explicit Fbank(const Params & p);
    // -> p.mel_frames(pcm.size()) x n_mels; none for less than two frames, which have no variance
    std::vector<float> compute(const std::vector<float> & pcm) const;

private:
    const Params &                   p_;
    std::vector<float>               window_;                // n_fft, the window in its middle
    std::vector<float>               mel_;                   // [n_mels][n_fft / 2 + 1]
    std::vector<std::pair<int, int>> mel_range_;             // bins where a filter is not 0
    std::vector<float>               twiddle_re_, twiddle_im_;
    std::vector<int>                 reversed_;
};

// Whole utterances, several in one graph.
class Encoder {
public:
    Encoder(const Shared & s, GraphRunner & gr) : s_(s), gr_(gr) {}
    // fbank[i]: frames x n_mels -> out[i]: encoder_frames(frames) x dec_embd, what fbank[i]
    // gives alone up to rounding; empty for an empty fbank[i]
    void forward(const std::vector<std::vector<float>> & fbank, std::vector<std::vector<float>> & out);

    // when set: "subsampled", "layer.<l>" and "projected" of the next forwards, the utterances one after the other
    Trace * trace = nullptr;

private:
    const Shared & s_;
    GraphRunner &  gr_;
};

// The decoder's keys and values: of the text, a token at a time, and of the audio, written once.
class CohereDecoderKVCachePool : public KVCachePool {
public:
    enum Group { kSelf, kCross };
    static constexpr int64_t kCrossBlock = 32; // frames that a write of the cross-attention stores side by side
    CohereDecoderKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots);
};

// The decoder of max_slots requests, each with its keys and values in its slot of the pool.
class Decoder {
public:
    Decoder(const Shared & s, GraphRunner & gr, int max_slots);
    Decoder(const Decoder &) = delete;
    Decoder & operator=(const Decoder &) = delete;

    // One request's encoder frames, dec_embd floats each, at most max_encoder_frames()
    struct Source {
        int           slot     = 0;
        const float * enc      = nullptr;
        int           n_frames = 0;
    };
    // New requests take their slots: nothing of the previous one is read again, and the
    // cross-attention keys and values are computed, once for the whole request.
    void begin(const std::vector<Source> & sources);

    // The next tokens of several slots, the same number of each (a prompt, or the token the
    // last call gave). Returns the most likely token after them, per slot. logits, when
    // asked for: vocab_size per slot, those the token was chosen from.
    std::vector<int32_t> forward(const std::vector<int> & slots, const std::vector<std::vector<int32_t>> & tokens,
                                 std::vector<float> * logits = nullptr);

    // tokens read, the prompt included
    int n_past(int slot) const { return int(kv_.length(kv_.kSelf, slot)); }

    // when set: "cross_k.<l>" and "cross_v.<l>" of begin(), [slot order][frames][heads][head_dim]
    Trace * trace = nullptr;

private:
    struct Graph { // of a step, run again by those of the same shape
        int64_t       n = 0, B = 0, text = 0, audio = 0; // tokens, items, positions read of the two caches
        bool          in_place = false;                  // item b is slot b, its caches are read where they lie
        uint64_t      used   = 0;                        // the last call that ran it
        ggml_cgraph * gf     = nullptr;
        ggml_tensor * tokens = nullptr, * pos = nullptr;
        KVReadRows    self, cross;
        KVWriteRows   next;
        ggml_tensor * self_mask = nullptr, * cross_mask = nullptr, * logits = nullptr, * best = nullptr;
    };
    Graph & graph(int64_t n, int64_t B, int64_t text, int64_t audio, bool in_place);

    const Shared &           s_;
    GraphRunner &            gr_;
    CohereDecoderKVCachePool kv_;
    std::vector<Graph>       graphs_;
    uint64_t                 calls_ = 0;
};

// What the decoder reads before the first token of a transcript. language: a code of
// s.languages, or empty for the model to detect it. Throws std::runtime_error for another.
std::vector<int32_t> prompt(const Shared & s, const std::string & language);

// Tokens -> UTF-8 text, a token at a time: special tokens are left out, and so are the
// spaces around the whole text. Bytes are held back until their character is complete.
class Detokenizer {
public:
    std::string add(const Shared & s, int32_t token);
    std::string finish(); // what is still held

private:
    std::string put(const std::string & text);
    std::string bytes_;          // a run of byte tokens
    std::string space_;          // white space not known to be inside the text yet
    bool        started_ = false;
};

} // namespace cohere_transcribe_2
} // namespace vwedjat
