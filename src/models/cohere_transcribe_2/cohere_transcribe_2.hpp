// Cohere Transcribe 2, internals shared by the files of this folder:
//   cohere_transcribe_2.cpp  hparams, weights, pipeline, schedulers, stage runners
//   fbank.cpp                log-mel features of whole utterances, the head of the encoder's graph
//   encoder.cpp              subsampling + conformer + projector over whole utterances
//   decoder.cpp              Transformer decoder over the slots of its K/V cache
//   slots.cpp                who owns a slot of that cache: the encoder, a request, nobody
//   tokenizer.cpp            the decoder prompt, tokens -> text

#pragma once

#include "core/kv_cache.hpp"
#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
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

struct FreeGgml {
    void operator()(ggml_context * ctx) const { ggml_free(ctx); }
    void operator()(ggml_backend_buffer_t buf) const { ggml_backend_buffer_free(buf); }
};
using GgmlContext = std::unique_ptr<ggml_context, FreeGgml>;
using GgmlBuffer  = std::unique_ptr<ggml_backend_buffer, FreeGgml>;

// Weights. The matrices keep the checkpoint's type; the small tensors (biases, norms,
// convolution kernels) are widened to F32, which ggml's element-wise ops and convolutions
// need. One small tensor of every layer is one device tensor with a row per layer.
struct FeedForwardWeights {
    ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr;
};

struct EncoderLayerWeights {
    FeedForwardWeights ff[2];
    ggml_tensor * o = nullptr; // queries, keys and values: QkvWeights
    ggml_tensor * pw1 = nullptr, * pw2 = nullptr;
};

// The features' two matrices, each as six blocks (fbank.cpp)
struct FbankWeights {
    ggml_tensor * dft = nullptr; // windowed cosines and sines, [6 * win_length, 2 * bins]
    ggml_tensor * mel = nullptr; // [6 * bins, n_mels]

    static FbankWeights declare(ModelLoader & ml, const Params & p);
};

// The encoder's query, key and value projections, one matrix of three times the rows per
// layer: one product instead of three. In a buffer of its own, because ModelLoader keeps a
// tensor of the file as it is.
class QkvWeights {
public:
    QkvWeights(ModelLoader & ml, const Params & p, ggml_backend_dev_t device);
    ggml_tensor * layer(uint32_t l) const { return layers_.at(l); } // [enc_embd, 3 * enc_embd]
    size_t        bytes() const { return ggml_backend_buffer_get_size(buf_.get()); }

private:
    GgmlContext                ctx_;
    GgmlBuffer                 buf_;
    std::vector<ggml_tensor *> layers_;
};

struct EncoderWeights {
    FbankWeights fbank;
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
    std::unique_ptr<QkvWeights>    qkv;
    std::unique_ptr<Weights>       audio;            // of the encoder's file, where it has one of its own (GGUF)
    ggml_backend_dev_t             device = nullptr; // null: loaded without weights
    bool                           flash_encoder = false; // the device has ggml's flash attention for the encoder's heads
};

// CPU threads of one stage's graphs. On the CPU the two stages compute at the same time, and
// ggml's threads spin while they wait for each other: more of them than CPUs is far slower.
int stage_threads(ggml_backend_dev_t device);

// The hparams and the tokenizer of `ml` and, with a device, its weights onto it.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

// Tensors of a network's last forward by name, for the tests that compare them with a reference.
using Trace = std::map<std::string, std::vector<float>>;

// The inputs of a graph with their data, which is copied once they have memory.
class GraphInputs {
public:
    ggml_tensor * add(ggml_context * ctx, const std::vector<int64_t> & shape, std::vector<float> data);
    ggml_tensor * add(ggml_context * ctx, const std::vector<int64_t> & shape, std::vector<int32_t> data);
    void          add(ggml_tensor * t, std::vector<int32_t> data);
    const std::vector<ggml_tensor *> & tensors() const { return tensors_; }
    void upload() const;

private:
    std::vector<ggml_tensor *>        tensors_;
    std::vector<std::vector<float>>   floats_; // of the tensor at the same index, or empty
    std::vector<std::vector<int32_t>> ints_;
};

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

// The features of whole utterances, normalized over each: [n_mels, frames of the longest, B],
// zeros past the end of each. n_frames[i] = p.mel_frames(pcm[i]->size()), at least two: one
// frame has no variance.
ggml_tensor * log_mel(ggml_context * ctx, const Params & p, const FbankWeights & w, GraphInputs & in,
                      const std::vector<const std::vector<float> *> & pcm, const std::vector<int64_t> & n_frames);

// The decoder's keys and values: of the text, a token at a time, and of the audio, written once.
class CohereDecoderKVCachePool : public KVCachePool {
public:
    enum Group { kSelf, kCross };
    static constexpr int64_t kCrossBlock = 32; // frames that a write of the cross-attention stores side by side
    CohereDecoderKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots);
};

// The encoder's output on the device, by decoder slot. Only the encoder writes a slot's frames,
// and only while its request is there; the decoder reads them once it has the request. The
// decoder's cache is not shared like this: a step of the decoder reads the slots of every item
// of its batch, those without a token too.
class EncodedFrames {
public:
    EncodedFrames(const Params & p, ggml_backend_dev_t device, int max_slots);
    int64_t       capacity() const { return capacity_; }  // frames of a slot
    ggml_tensor * table() const { return table_; }        // [dec_embd, capacity * (max_slots + 1)]
    int           spare() const { return spare_; }        // one more slot, the encoder's own
    std::vector<float> get(int slot, int64_t n_frames) const;
    void               set(int slot, const std::vector<float> & frames) const;

private:
    int64_t       capacity_ = 0;
    int           spare_    = 0;
    GgmlContext   ctx_;
    GgmlBuffer    buf_;
    ggml_tensor * table_ = nullptr;
};

// Whole utterances, from their samples to the frames that the decoder attends to.
// Graphs ("parts", numbered from 1) run on the device one after the other, and submit() does
// not wait for them where the device has events. One thread submits, any thread waits.
class Encoder {
public:
    explicit Encoder(const Shared & s);
    ~Encoder();
    Encoder(const Encoder &) = delete;
    Encoder & operator=(const Encoder &) = delete;

    // What a part takes at once: its features, subsampling and attention are padded to its longest.
    static constexpr size_t  kPartClips   = 32;
    static constexpr int64_t kPartSeconds = 480;

    // The frames of utterance i, of at least two mel frames, go to slot slots[i], which must
    // stay reserved until the part is done. -> the part's number
    int64_t submit(const std::vector<const std::vector<float> *> & pcm, const std::vector<int> & slots, const EncodedFrames & to);

    void wait(int64_t part);
    // false also when the device cannot tell: only wait() then knows
    bool done(int64_t part);
    bool can_poll() const { return event_done_ != nullptr; }

    // when set: "features", "subsampled", "layer.<l>" and "projected" of the next parts, the
    // utterances one after the other; submit() then waits
    Trace * trace = nullptr;

private:
    class Lane;
    Lane & lane(int64_t part) { return *lanes_[size_t(part) % lanes_.size()]; }
    void   finished(int64_t part);

    const Shared &                     s_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    int64_t                            parts_ = 0; // submitted
    bool (*event_done_)(ggml_backend_event_t) = nullptr;
    std::mutex                         mu_;
    int64_t                            finished_ = 0; // the last part known to be done
};

// The decoder over the slots of its cache.
class Decoder {
public:
    Decoder(const Shared & s, GraphRunner & gr, CohereDecoderKVCachePool & kv);
    Decoder(const Decoder &) = delete;
    Decoder & operator=(const Decoder &) = delete;

    struct Source {
        int     slot     = 0; // of the cache and of the frames
        int64_t n_frames = 0;
    };
    // New requests take their slots: the caches there are set to zero, so that not even a NaN of
    // the request before can get past a mask, and the cross-attention keys and values are
    // computed, once for the whole request.
    void begin(const std::vector<Source> & sources, const EncodedFrames & frames);
    void end(int slot);

    // The next tokens of several slots, the same number of each (a prompt, or the token the
    // last call gave). Returns the most likely token after them, per slot. logits, when
    // asked for: vocab_size per slot, those the token was chosen from.
    std::vector<int32_t> forward(const std::vector<int> & slots, const std::vector<std::vector<int32_t>> & tokens,
                                 std::vector<float> * logits = nullptr);

    // tokens read, the prompt included
    int n_past(int slot) const { return int(lengths_.at(size_t(slot)).text); }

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
    // the rows of `rows` for n positions of each slot from its first[i]
    void set_rows(const KVWriteRows & rows, const std::vector<int> & slots, const std::vector<int64_t> & first) const;

    const Shared &             s_;
    GraphRunner &              gr_;
    CohereDecoderKVCachePool & kv_;
    // Positions held. KVCachePool keeps them too, but forgets them only together with 32 writes
    // of zeros and as many waits for the device, for every slot: begin() does it in one graph.
    struct Length {
        int64_t text = 0, audio = 0;
    };
    std::vector<Length>        lengths_;
    std::vector<Graph>         graphs_;
    uint64_t                   calls_ = 0;
};

// Who owns each slot of the decoder. The encoder's thread reserves a slot before it encodes a
// request; the decoder's thread claims it when the request arrives there and releases it at the
// request's end. A free slot needs no cleaning: the encoder's parts write in order, and
// Decoder::begin() empties the caches.
//
// A cancelled request never reaches the decoder, which is not told, so nobody returns its slot.
// Requests arrive in the order of their leases, so a claim takes back the unclaimed ones before
// it. When every slot waits for that and no request can get one to go and claim it, one goes
// with a ticket instead: a lease without a slot, for a request that brings its frames along.
class SlotLedger {
public:
    struct Lease {
        int32_t id   = 0;  // 0: none
        int     slot = -1; // -1: a ticket
        int64_t part = 0;  // of the encoder that writes the slot's frames
    };
    explicit SlotLedger(int n_slots) : used_(size_t(n_slots), false), free_(n_slots) {}

    // the encoder's thread
    int                available();    // slots that reserve() can give
    std::vector<Lease> reserve(int n); // the lowest ones
    Lease              ticket();
    void               submitted(int32_t id, int64_t part);
    void               drop(const std::vector<Lease> & leases);

    // the decoder's thread
    Lease claim(int32_t id);
    // A slot for a claimed ticket. False when none is free: call again later, the encoder
    // leaves the next free one.
    bool  seat(Lease & ticket);
    void  release(const Lease & lease); // claimed

private:
    struct Held {
        Lease lease;
        bool  claimed = false;
        bool  waits   = false; // a claimed ticket without a slot yet
    };
    using Leases = std::map<int32_t, Held>;
    int              lowest();                    // takes the lowest free slot
    Leases::iterator give_back(Leases::iterator); // -> the next one

    std::mutex        mu_;
    std::vector<bool> used_;
    Leases            held_;
    int               free_    = 0;
    int               waiting_ = 0; // claimed tickets without a slot
    int32_t           next_id_ = 1;
};

// What the decoder reads before the first token of a transcript. language: a code of
// s.languages, or empty for the model to detect it. Throws std::runtime_error for another.
std::vector<int32_t> prompt(const Shared & s, const std::string & language);

// The index in s.languages of what a client asked for ("ja", "JA", "ja-JP"); -1, for the model
// to detect it, when that is empty, "auto" or a language the model does not have.
int32_t find_language(const Shared & s, const std::string & asked);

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
