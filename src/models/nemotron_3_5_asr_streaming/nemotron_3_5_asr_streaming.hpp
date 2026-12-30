#pragma once

// Nemotron 3.5 ASR internals, shared by the files of this folder:
//   nemotron_3_5_asr_streaming.cpp  hparams, weights, pipeline, stage runner (glue, streaming geometry)
//   features.cpp      log-mel front end (CPU)
//   encoder.cpp       cache-aware FastConformer
//   decoder.cpp       RNNT predictor + joint, greedy decode, detokenize

#include <vwedjat/model_runner.hpp>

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

namespace nemotron_3_5_asr_streaming {

// transformers' tensor names -> the GGUF (NeMo) names the model declares
const std::vector<ModelLoader::NameRule> & hf_tensor_names();

struct Params {
    // audio front end
    uint32_t sample_rate    = 0;
    uint32_t n_mels         = 0;
    uint32_t n_fft          = 0;
    uint32_t hop_length     = 0;     // samples per mel frame (window_stride * sample_rate)
    uint32_t win_length     = 0;     // samples per STFT window (window_size * sample_rate)
    float    preemph        = 0.0f;
    float    dither         = 0.0f;  // training only; streaming inference adds none
    float    log_zero_guard = 0.0f;  // log(mel + guard)
    bool     hann_periodic  = false; // false: symmetric Hann, as torch.hann_window(periodic=False)

    // encoder
    uint32_t n_layer        = 0;
    uint32_t n_embd         = 0;     // d_model
    uint32_t n_head         = 0;
    uint32_t n_ff           = 0;     // d_ff
    uint32_t conv_kernel    = 0;     // depthwise conv of the conformer conv module
    uint32_t subsampling    = 1;
    uint32_t sub_channels   = 0;     // channels of the subsampling convs
    uint32_t pos_emb_max    = 0;     // relative positions: 2 * pos_emb_max - 1
    uint32_t left_context   = 0;     // encoder frames of attention cache
    uint32_t right_context  = 0;     // encoder frames of lookahead
    bool     xscaling       = false; // scale the subsampled input by sqrt(d_model)

    // NeMo's cache-aware streaming geometry (CacheAwareStreamingConfig), fixed by the
    // subsampling: a chunk after the first re-reads `pre_encode_cache` mel frames of the
    // previous one and drops the `drop_extra` encoder frames they produce.
    uint32_t pre_encode_cache = 9;
    uint32_t drop_extra       = 2;

    // RNNT decoder
    uint32_t vocab_size     = 0;     // text pieces + blank
    uint32_t blank_id       = 0;
    uint32_t pred_embd      = 0;
    uint32_t pred_hidden    = 0;
    uint32_t pred_layers    = 0;
    uint32_t joint_dim      = 0;
    uint32_t max_symbols    = 0;     // per encoder frame
    uint32_t n_prompts      = 0;     // language prompts

    // encoder frames per streaming step
    int64_t chunk_enc() const { return int64_t(right_context) + 1; }
    // new mel frames per streaming step: (right context + 1) encoder frames
    int64_t chunk_frames() const { return chunk_enc() * subsampling; }
    // the same in PCM samples, the unit of the asr stage
    int64_t chunk_samples() const { return chunk_frames() * hop_length; }
    // mel frames the encoder reads per step: the causal first chunk, then overlap + new frames
    int64_t first_chunk_mel() const { return 1 + int64_t(subsampling) * right_context; }
    int64_t chunk_mel() const { return pre_encode_cache + chunk_frames(); }
    // zero mel frames in front of a stream, which make its first chunk as long as the others
    int64_t first_pad() const { return chunk_mel() - first_chunk_mel(); }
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

// Relative positional encoding, as transformers computes it (no checkpoint needs to store
// it): row r is position max_len - 1 - r, interleaved sin / cos of position * 10000^(-2i/d).
// ggml shape {d, 2 * max_len - 1}.
std::vector<float> rel_pos_encoding(int64_t d, int64_t max_len);

struct EncoderWeights {
    ggml_tensor * sub_conv_w[5] = {}, * sub_conv_b[5] = {};           // pre_encode.conv.{0,2,3,5,6}
    ggml_tensor * sub_out_w = nullptr, * sub_out_b = nullptr;
    ggml_tensor * pos_emb   = nullptr;                                // [n_embd, 2 * pos_emb_max - 1]
    std::vector<ConformerLayer> layers;

    static EncoderWeights declare(ModelLoader & ml, const Params & p);
};

struct DecoderWeights {
    ggml_tensor * embed = nullptr;                                    // [pred_embd, vocab_size]
    struct Lstm { ggml_tensor * w_ih, * w_hh, * b_ih, * b_hh; };      // gates i, f, g, o
    std::vector<Lstm> lstm;
    ggml_tensor * joint_enc_w = nullptr, * joint_enc_b = nullptr;     // encoder frame -> joint
    ggml_tensor * joint_pred_w = nullptr, * joint_pred_b = nullptr;   // predictor state -> joint
    ggml_tensor * joint_out_w = nullptr, * joint_out_b = nullptr;     // joint -> vocab logits
    ggml_tensor * prompt_w[2] = {}, * prompt_b[2] = {};               // language prompt fusion MLP

    static DecoderWeights declare(ModelLoader & ml, const Params & p);
};

// Everything the runners share, owned by the model. Read-only once loaded.
struct Shared {
    Params                         p;
    ggml_backend_dev_t             device = nullptr; // where the weights are; null without weights
    EncoderWeights                 enc;
    DecoderWeights                 dec;
    std::vector<float>             mel_fb;     // [n_fft / 2 + 1, n_mels], on the CPU
    std::vector<std::string>       vocab;      // SentencePiece pieces, without blank
    std::map<std::string, int32_t> prompt_ids; // "en-US" -> prompt id; ids have aliases
};

// The prompt of a request's language, or of one without a language (null): the "auto"
// prompt, -1 in a checkpoint without prompts. A language is an entry of the checkpoint
// ("en-US", "auto"), case ignored; one without a region that has no entry of its own ("vi")
// is the prompt its regions share ("vi-VN"). `why` says why there is none, and is empty
// otherwise.
int32_t language_prompt(const Shared & s, const std::string * language, std::string & why);

// Fills `s` from a checkpoint: the hparams, and with a device the weights on it, the
// filterbank, the vocab and the prompts. Refuses the variants the code does not
// implement. `weights` owns the tensors.
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

// Log-mel spectrogram on the CPU, as NeMo's FilterbankFeatures without normalization:
// pre-emphasis, centered STFT (n_fft / 2 zeros each side), Hann window centered in
// n_fft, power spectrum, mel filterbank, log(x + guard).
class Features {
public:
    explicit Features(const Shared & s);

    // Frames of audio[0, n), n_mels floats each, appended to `out`. pad_left: the
    // stream starts here (n_fft / 2 zeros in front); otherwise audio[0, n_fft / 2)
    // is the left context of the first frame. Returns the number of frames.
    int compute(const float * audio, size_t n, bool pad_left, std::vector<float> & out) const;

private:
    const Params &                    p_;
    const std::vector<float> &        fb_;     // [n_mels][n_bins]
    std::vector<float>                window_; // [win_length]
    std::vector<std::pair<int, int>>  swaps_;  // FFT bit reversal
    std::vector<float>                tw_re_, tw_im_;
    std::vector<int>                  fb_begin_, fb_end_; // nonzero span of each filter
};

// The batches of live streams have any size. The graphs run at the next of a few, 1, 2, 3, 4, 6,
// 8, 12, 16, 24, 32, .. (at most `max`): each is built once and keeps its memory, and CUDA replays
// it. What fills a batch up is ignored.
int64_t batch_shape(int64_t n, int64_t max);
int64_t max_padding(int64_t max); // the most items that fill a batch of 1 .. max up

// State rows of a batch of B items: its slots, then a row each of those after the slots for
// the items that fill it up. No row twice: two writes to one row are undefined.
std::vector<int32_t> state_rows(const std::vector<int> & slots, int64_t B, int max_slots);

// One stream's chunk for the encoder.
struct EncoderInput {
    int           slot         = 0;
    const float * mel          = nullptr; // the chunk's mel frames, n_mels each
    int           cache_filled = 0;       // encoder frames already in this slot's cache
    int           prompt       = -1;      // language prompt id, -1 for none
    bool          first        = false;   // mel starts with the stream's first chunk: first_pad() zero frames, then its frames
};

// The relative shift of Transformer-XL (NeMo's rel_shift) for keys oldest first, as a view.
// scores [n_keys + n_frames - 1, n_frames, ..]: a row per relative position, the farthest back
// first. Returns [n_keys, n_frames, ..]: the frames are the newest keys, so frame i's scores
// start n_frames - 1 - i rows down its column.
ggml_tensor * rel_scores(ggml_context * ctx, ggml_tensor * scores, int64_t n_keys);

// The encoder's projected keys and values of the last left_context + chunk_enc() frames of each
// stream: a ring of chunks, laid out as the attention products read them.
class NemotronEncoderKVCachePool : public KVCachePool {
public:
    static constexpr int kSelf = 0;

    NemotronEncoderKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots, int max_batch);

    // A new stream, whose first chunk goes to this block of the ring.
    void start(int slot, int ring_block);

private:
    int64_t chunk_; // encoder frames of a chunk: a block
};

// Cache-aware FastConformer, one chunk of each of several streams per call.
// Keeps the attention K/V and conv caches of `max_slots` streams on the device; a call takes
// up to `max_batch` of them, in one of a few batch sizes.
class Encoder {
public:
    Encoder(const Shared & s, GraphRunner & gr, int max_slots, int max_batch);
    ~Encoder();
    Encoder(const Encoder &) = delete;
    Encoder & operator=(const Encoder &) = delete;

    // One graph for the items' chunks, chunk_mel() mel frames from item.mel; the streams can
    // be at different points. At most one item per slot. out: for item i, chunk_enc()
    // joint-projected frames of joint_dim floats from i * chunk_enc() * joint_dim.
    void forward(const std::vector<EncoderInput> & items, std::vector<float> & out);

    // A new stream starts in this slot. ring_block: the block of the attention cache its first
    // chunk goes to. Every position gives the same stream up to rounding; streams start at 0 so
    // that a stream repeats exactly.
    void reset_slot(int slot, int ring_block = 0);

private:
    void precompute();
    void build(int64_t B, bool fuse, uint64_t key);

    const Shared &        s_;
    GraphRunner &         gr_;
    int                   max_slots_;
    int                   max_batch_;          // items in one forward()
    struct Graph {                             // the allocated graph of a shape
        uint64_t      key        = 0;
        uint64_t      generation = 0;          // the runner's, for the key, when it was allocated
        uint64_t      used       = 0;          // the call that last ran it
        ggml_cgraph * gf         = nullptr;
        ggml_tensor * mel_in = nullptr, * mask = nullptr, * pos_ids = nullptr, * conv_rows = nullptr;
        KVReadRows    past;                                                      // the items' rings
        KVWriteRows   next;                                                      // where their chunks go
        ggml_tensor * sub_mask[2] = {nullptr, nullptr};                          // zeroes the history of first chunks
        ggml_tensor * onehot = nullptr, * proj = nullptr;
    };
    std::map<uint64_t, Graph> graphs_;
    uint64_t                  calls_ = 0;
    NemotronEncoderKVCachePool kv_;
    ggml_context *        ctx_ = nullptr;      // the other state tensors
    ggml_backend_buffer_t buf_ = nullptr;      // on the weights' device
    struct LayerState {
        ggml_tensor * conv;                    // [n_embd, conv_kernel - 1, max_slots + max_padding()] depthwise conv inputs
        ggml_tensor * pos;                     // [head_dim, rows, n_head] linear_pos(pos_emb window), chunk-invariant
    };
    std::vector<LayerState> state_;
    std::vector<float>      silence_;          // mel frames of the items that fill a batch up to a shape in use
};

// One slot's encoder frames for the decoder.
struct DecoderInput {
    int           slot = 0;
    const float * enc  = nullptr; // joint-projected encoder frames, joint_dim each
};

// RNNT predictor + joint, greedy decode. Predictor state per slot, on the CPU.
class Decoder {
public:
    Decoder(const Shared & s, GraphRunner & gr, int max_slots);

    // n_frames encoder frames of each item, at most one item per slot. Returns, per item,
    // the tokens to show.
    std::vector<std::vector<int32_t>> greedy(const std::vector<DecoderInput> & items, int n_frames);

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

    const Shared &    s_;
    GraphRunner &     gr_;
    std::vector<Slot> slots_;
    std::map<int64_t, PredictorGraph> predictor_graphs_; // by batch shape
    std::map<int, JointGraph>         joint_graphs_;     // by shape of the number of frames
};

} // namespace nemotron_3_5_asr_streaming
} // namespace vwedjat
