// Cohere Transcribe 2 (conformer encoder + autoregressive Transformer decoder), on a tiny
// checkpoint with random weights written here, on the CPU: an utterance in a padded batch
// against the utterance alone, transcripts that join and leave the decoder at different
// steps, the pipeline against the networks called directly, the GGUF of the checkpoint
// against its safetensors, and the variants it refuses.
//
// With a real checkpoint (CohereLabs/cohere-transcribe-2.0-nano):
//   VWEDJAT_TEST_COHERE=<folder with model.safetensors, config.json, generation_config.json,
//                        processor_config.json and tokenizer.json, or a GGUF that
//                        tools/convert/cohere_transcribe_to_gguf.py made of it>
//   VWEDJAT_TEST_COHERE_WAV=<16 kHz mono WAV, no longer than the model takes (35 s)>
//   VWEDJAT_TEST_COHERE_DEVICE=<device of `vwedjat devices`>
// the same is checked on the WAV and two cuts of it, on a GPU (the first one, or the one
// named; skipped without). With VWEDJAT_TEST_COHERE_TEXT=<expected transcript> the
// pipeline's text must match it. With VWEDJAT_TEST_COHERE_GGUF=<a GGUF of the folder>
// besides the folder, every weight and hparam of the two is compared, on any machine.

#include <vwedjat/vwedjat.hpp>

#include <ggml.h>
#include <gguf.h>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "models/cohere_transcribe_2_asr_offline/cohere_transcribe_2_asr_offline.hpp"

#ifdef VWEDJAT_TEST_HAS_WAV
#include "serve/audio.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::cohere_transcribe_2_asr_offline;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// `fn` throws an exception whose message contains `needle`
static void check_throws(const std::string & needle, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        if (std::string(e.what()).find(needle) != std::string::npos) return;
        std::fprintf(stderr, "threw \"%s\", expected it to mention \"%s\"\n", e.what(), needle.c_str());
        std::exit(1);
    }
    std::fprintf(stderr, "did not throw (expected \"%s\")\n", needle.c_str());
    std::exit(1);
}

// max |a - b| / max |b|
static double rel_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double diff = 0, scale = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff  = std::max(diff, double(std::fabs(a[i] - b[i])));
        scale = std::max(scale, double(std::fabs(b[i])));
    }
    return scale > 0 ? diff / scale : diff;
}

//
// a tiny checkpoint
//

// A safetensors file, tensor by tensor; shapes in PyTorch order.
class SafetensorsWriter {
public:
    explicit SafetensorsWriter(bool bf16) : bf16_(bf16) {}

    // random but fixed values: offset + scale * [-1, 1)
    void add(const std::string & name, const std::vector<int64_t> & shape, float scale, float offset = 0.0f) {
        const size_t from = data_.size();
        int64_t n = 1;
        for (const int64_t s : shape) n *= s;
        for (int64_t i = 0; i < n; ++i) {
            seed_ = seed_ * 1664525u + 1013904223u;
            const float v = offset + scale * (float(seed_ >> 8) / float(1 << 23) - 1.0f);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const uint16_t h = uint16_t(u >> 16); // bf16 = the high half of the f32
            if (bf16_) data_.append(reinterpret_cast<const char *>(&h), 2);
            else       data_.append(reinterpret_cast<const char *>(&v), 4);
        }
        entry(name, bf16_ ? "BF16" : "F32", shape, from);
    }
    void add_counter(const std::string & name) {
        const size_t from = data_.size();
        data_.append(8, '\0');
        entry(name, "I64", {1}, from);
    }
    void write(const fs::path & path) const {
        const std::string header = "{" + header_ + "}";
        std::ofstream out(path, std::ios::binary);
        const uint64_t n = header.size();
        for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
        out << header << data_;
        CHECK(out.good());
    }

private:
    void entry(const std::string & name, const char * dtype, const std::vector<int64_t> & shape, size_t from) {
        std::string dims;
        for (const int64_t s : shape) dims += (dims.empty() ? "" : ",") + std::to_string(s);
        header_ += (header_.empty() ? "\"" : ",\"") + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + dims +
                   "],\"data_offsets\":[" + std::to_string(from) + "," + std::to_string(data_.size()) + "]}";
    }

    const bool  bf16_;
    uint32_t    seed_ = 12345;
    std::string header_, data_;
};

const int kPromptTokens = 6;  // the start token and the five of the prompt
const int kMaxLength    = 40; // tokens of a transcript, the prompt included

static std::string tiny_config() {
    return R"({
        "model_type": "cohere_asr_v2", "tie_word_embeddings": true, "eos_token_id": 3, "decoder_start_token_id": 4,
        "encoder_config": {"hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 32,
                           "hidden_act": "silu", "attention_bias": false, "mlp_bias": true, "rms_norm_eps": 1e-6,
                           "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "convolution_bias": true,
                           "conv_kernel_size": 3, "subsampling_factor": 8, "subsampling_conv_channels": 4,
                           "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2, "num_mel_bins": 16,
                           "attention_output_bias": true, "feed_forward_residual_scale": 0.5, "qk_norm": true,
                           "subsampling_act": "silu"},
        "decoder_config": {"vocab_size": 24, "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 4,
                           "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 32, "hidden_act": "silu",
                           "rms_norm_eps": 1e-6, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                           "attention_bias": false, "mlp_bias": false, "encoder_hidden_size": 16}
    })";
}

// 2 conformer layers of 16 dims, 2 decoder layers of 16 dims with 4 query heads of 8 over 2
// key/value heads, 16 mel bins, 24 pieces; the front end is the real one.
static std::string write_tiny_checkpoint(const fs::path & dir, bool bf16) {
    const int64_t d = 16, dk = 8, ff = 32, K = 3, c = 4, bins = 2, V = 24, D = 16, H = 4, Hkv = 2;
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << tiny_config();
    std::ofstream(dir / "generation_config.json") << "{\"max_length\": " << kMaxLength << "}";
    std::ofstream(dir / "processor_config.json") << R"({"feature_extractor": {"sampling_rate": 16000, "feature_size": 16,
        "n_fft": 512, "win_length": 400, "hop_length": 160, "preemphasis": 0.97, "max_audio_clip_s": 5}})";
    // 0xC3 0xA9 is "é"
    const char * pieces[] = {"<unk>", "<|nospeech|>", "<pad>", "<|endoftext|>", "\xE2\x96\x81", "<|startofcontext|>",
                             "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|unklang|>", "\xE2\x96\x81the", "a", "b", ",",
                             "\xE2\x96\x81to", "<0xC3>", "<0xA9>", "c", "d", "e", "f", "g", "h", "i"};
    std::ofstream vocab(dir / "tokenizer.json");
    vocab << R"({"model": {"vocab": {)";
    for (int i = 0; i < int(V); ++i) vocab << (i ? ", \"" : "\"") << pieces[i] << "\": " << i;
    vocab << "}}}";
    vocab.close();

    SafetensorsWriter w(bf16);
    for (const char * id : {"0", "2", "3", "5", "6"}) {
        const bool        pointwise = *id == '3' || *id == '6';
        const std::string pre       = std::string("encoder.pre_encode.conv.") + id;
        w.add(pre + ".weight", pointwise ? std::vector<int64_t>{c, c, 1, 1} : std::vector<int64_t>{c, 1, 3, 3}, 0.5f);
        w.add(pre + ".bias", {c}, 0.3f);
    }
    w.add("encoder.pre_encode.out.weight", {d, c * bins}, 0.5f);
    w.add("encoder.pre_encode.out.bias", {d}, 0.1f);
    for (int l = 0; l < 2; ++l) {
        const std::string pre = "encoder.layers." + std::to_string(l) + ".";
        for (const char * n : {"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"}) {
            w.add(pre + n + ".weight", {d}, 0.2f, 1.0f);
        }
        for (const char * f : {"feed_forward1.", "feed_forward2."}) {
            for (const char * m : {"gate_proj", "up_proj"}) {
                w.add(pre + f + m + ".weight", {ff, d}, 0.3f);
                w.add(pre + f + m + ".bias", {ff}, 0.1f);
            }
            w.add(pre + f + "down_proj.weight", {d, ff}, 0.3f);
            w.add(pre + f + "down_proj.bias", {d}, 0.1f);
        }
        for (const char * m : {"linear_q", "linear_k", "linear_v", "linear_out"}) w.add(pre + "self_attn." + m + ".weight", {d, d}, 0.4f);
        w.add(pre + "self_attn.linear_out.bias", {d}, 0.1f);
        w.add(pre + "self_attn.q_norm.weight", {dk}, 0.2f, 1.0f);
        w.add(pre + "self_attn.k_norm.weight", {dk}, 0.2f, 1.0f);
        w.add(pre + "conv.pointwise_conv1.weight", {2 * d, d, 1}, 0.3f);
        w.add(pre + "conv.pointwise_conv1.bias", {2 * d}, 0.1f);
        w.add(pre + "conv.depthwise_conv.weight", {d, 1, K}, 0.5f);
        w.add(pre + "conv.depthwise_conv.bias", {d}, 0.1f);
        w.add(pre + "conv.batch_norm.weight", {d}, 0.2f, 1.0f);
        w.add(pre + "conv.batch_norm.bias", {d}, 0.1f);
        w.add(pre + "conv.batch_norm.running_mean", {d}, 0.2f);
        w.add(pre + "conv.batch_norm.running_var", {d}, 0.3f, 1.0f);
        w.add_counter(pre + "conv.batch_norm.num_batches_tracked");
        w.add(pre + "conv.pointwise_conv2.weight", {d, d, 1}, 0.3f);
        w.add(pre + "conv.pointwise_conv2.bias", {d}, 0.1f);
    }
    w.add("encoder.final_norm.weight", {d}, 0.2f, 1.0f);

    const std::string root = "transf_decoder._decoder.";
    w.add(root + "encoder_bridge.weight", {D, d}, 0.5f);
    w.add(root + "embedding.token_embedding.weight", {V, D}, 0.5f);
    for (int l = 0; l < 2; ++l) {
        const std::string pre = root + "layers." + std::to_string(l) + ".";
        for (const char * n : {"self_norm", "cross_norm", "ffn_norm"}) w.add(pre + n + ".weight", {D}, 0.2f, 1.0f);
        w.add(pre + "self_attention.q_proj.weight", {H * dk, D}, 0.5f);
        w.add(pre + "self_attention.k_proj.weight", {Hkv * dk, D}, 0.5f);
        w.add(pre + "self_attention.v_proj.weight", {Hkv * dk, D}, 0.5f);
        w.add(pre + "self_attention.o_proj.weight", {D, H * dk}, 1.5f);
        for (const char * m : {"q_proj", "k_proj", "v_proj"}) w.add(pre + "cross_attention." + m + ".weight", {H * dk, D}, 0.8f);
        w.add(pre + "cross_attention.o_proj.weight", {D, H * dk}, 0.8f);
        for (const char * a : {"self_attention.", "cross_attention."}) {
            w.add(pre + a + "q_norm.weight", {dk}, 0.2f, 1.0f);
            w.add(pre + a + "k_norm.weight", {dk}, 0.2f, 1.0f);
        }
        w.add(pre + "ffn.gate_proj.weight", {ff, D}, 0.5f);
        w.add(pre + "ffn.up_proj.weight", {ff, D}, 0.5f);
        w.add(pre + "ffn.down_proj.weight", {D, ff}, 0.5f);
    }
    w.add(root + "final_norm.weight", {D}, 0.2f, 1.0f);
    // what a real checkpoint has besides, and the model does not read
    w.add("preprocessor.featurizer.window", {4}, 1.0f);
    w.add("aux_ctc.head.weight", {4}, 1.0f);
    w.write(dir / "model.safetensors");
    SafetensorsWriter scales(false);
    scales.add("encoder.layers.0.scale", {1}, 1.0f);
    scales.write(dir / "fp8_scales.safetensors");
    return dir.string();
}

// The GGUF of a tiny checkpoint, with the keys tools/convert/cohere_transcribe_to_gguf.py
// writes and the tensors as they are stored; with `q8`, the products whose rows hold a
// whole block of 32 values, which are the last ones of the feed-forwards and of the
// decoder's attentions, are quantized.
static std::string write_tiny_gguf(const std::string & folder, bool q8, const char * arch = "cohere-transcribe-2") {
    const auto st = ModelLoader::open(folder);
    const ggml_init_params params = {size_t(4) << 20, nullptr, /*no_alloc =*/ false};
    ggml_context * ctx = ggml_init(params);
    gguf_context * g   = gguf_init_empty();

    gguf_set_val_str (g, "general.architecture", arch);
    const std::string root = "cohere-transcribe-2.", f = root + "features.", e = root + "encoder.", d = root + "decoder.";
    const auto u32  = [&](const std::string & key, uint32_t v) { gguf_set_val_u32(g, key.c_str(), v); };
    const auto f32  = [&](const std::string & key, float v) { gguf_set_val_f32(g, key.c_str(), v); };
    const auto flag = [&](const std::string & key, bool v) { gguf_set_val_bool(g, key.c_str(), v); };
    const auto str  = [&](const std::string & key, const char * v) { gguf_set_val_str(g, key.c_str(), v); };
    u32(f + "sampling_rate", 16000); u32(f + "feature_size", 16);   u32(f + "n_fft", 512);
    u32(f + "win_length", 400);      u32(f + "hop_length", 160);    f32(f + "preemphasis", 0.97f);
    f32(f + "max_audio_clip_s", 5.0f);
    u32(e + "hidden_size", 16);      u32(e + "num_hidden_layers", 2);         u32(e + "num_attention_heads", 2);
    u32(e + "intermediate_size", 32); u32(e + "conv_kernel_size", 3);         u32(e + "subsampling_factor", 8);
    u32(e + "subsampling_conv_channels", 4); u32(e + "subsampling_conv_kernel_size", 3); u32(e + "subsampling_conv_stride", 2);
    u32(e + "num_mel_bins", 16);     str(e + "hidden_act", "silu");           str(e + "subsampling_act", "silu");
    flag(e + "attention_bias", false); flag(e + "attention_output_bias", true); flag(e + "mlp_bias", true);
    flag(e + "convolution_bias", true); flag(e + "qk_norm", true);            f32(e + "feed_forward_residual_scale", 0.5f);
    f32(e + "rms_norm_eps", 1e-6f);  str(e + "rope_type", "default");         f32(e + "rope_theta", 10000.0f);
    u32(d + "vocab_size", 24);       u32(d + "hidden_size", 16);              u32(d + "num_hidden_layers", 2);
    u32(d + "num_attention_heads", 4); u32(d + "num_key_value_heads", 2);     u32(d + "head_dim", 8);
    u32(d + "intermediate_size", 32); str(d + "hidden_act", "silu");          u32(d + "encoder_hidden_size", 16);
    flag(d + "attention_bias", false); flag(d + "mlp_bias", false);           f32(d + "rms_norm_eps", 1e-6f);
    str(d + "rope_type", "default"); f32(d + "rope_theta", 10000.0f);
    u32(root + "eos_token_id", 3);   u32(root + "decoder_start_token_id", 4); flag(root + "tie_word_embeddings", true);
    u32(root + "generation.max_length", uint32_t(kMaxLength));
    const std::vector<std::string> vocab = st->get_str_array({nullptr, "tokenizer.json:model.vocab"});
    std::vector<const char *> pieces;
    for (const std::string & piece : vocab) pieces.push_back(piece.c_str());
    gguf_set_arr_str(g, (root + "tokenizer.vocab").c_str(), pieces.data(), pieces.size());

    const auto starts = [](const std::string & name, const char * prefix) { return name.rfind(prefix, 0) == 0; };
    size_t quantized = 0;
    for (const TensorInfo & t : st->tensors()) {
        if (starts(t.name, "aux_ctc.") || starts(t.name, "preprocessor.") || t.type == GGML_TYPE_COUNT ||
            fs::path(t.file).filename() != "model.safetensors") continue;
        const bool product = t.name.find("down_proj.weight") != std::string::npos || t.name.find("o_proj.weight") != std::string::npos;
        const ggml_type type = q8 && product ? GGML_TYPE_Q8_0 : t.type;
        ggml_tensor * out = ggml_new_tensor(ctx, type, int(t.shape.size()), t.shape.data());
        ggml_set_name(out, t.name.c_str());
        if (type == t.type) {
            std::ifstream in(t.file, std::ios::binary);
            in.seekg(std::streamoff(t.offset));
            CHECK(in.read(static_cast<char *>(out->data), std::streamsize(t.size)));
        } else {
            const std::vector<float> x = st->read_host(t.name, t.shape);
            ggml_quantize_chunk(type, x.data(), out->data, 0, ggml_nrows(out), out->ne[0], nullptr);
            ++quantized;
        }
        gguf_add_tensor(g, out);
    }
    CHECK(quantized == (q8 ? 2 * 2 + 2 * 3 : 0)); // 2 a conformer layer, 3 a decoder layer
    const std::string path = folder + (q8 ? ".q8_0" : "") + "." + arch + ".gguf";
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

// a tone that drifts, with some noise: features that differ from frame to frame
static std::vector<float> test_signal(size_t n, float f0, uint32_t seed) {
    std::vector<float> pcm(n);
    double phase = 0;
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        phase += 2.0 * 3.14159265358979 * (f0 + 300.0 * std::sin(double(i) / 2500.0)) / 16000.0;
        pcm[i] = 0.4f * float(std::sin(phase)) + 0.02f * (float(seed >> 8) / float(1 << 23) - 1.0f);
    }
    return pcm;
}

using Tokens = std::vector<std::vector<int32_t>>;

// The model's networks on one device, as its stage runners hold them.
struct Networks {
    static constexpr int kSlots = 8;

    Shared                       s;
    std::unique_ptr<Weights>     weights;
    std::unique_ptr<GraphRunner> gr, gr_dec;
    std::unique_ptr<Features>    features;
    std::unique_ptr<Encoder>     encoder;
    std::unique_ptr<Decoder>     decoder;

    Networks(const std::string & path, ggml_backend_dev_t device) {
        auto ml = ModelLoader::open(path);
        load(*ml, device, s, weights);
        gr       = std::make_unique<GraphRunner>(device);
        gr_dec   = std::make_unique<GraphRunner>(device);
        features = std::make_unique<Features>(s);
        encoder  = std::make_unique<Encoder>(s, *gr);
        decoder  = std::make_unique<Decoder>(s, *gr_dec, kSlots);
    }

    std::vector<std::vector<float>> encode(const std::vector<std::vector<float>> & pcm) {
        std::vector<std::vector<float>> mel(pcm.size()), enc;
        std::vector<const std::vector<float> *> in;
        for (size_t i = 0; i < pcm.size(); ++i) {
            CHECK(features->compute(pcm[i], mel[i]) == int64_t(pcm[i].size() / s.p.hop_length));
            in.push_back(&mel[i]);
        }
        encoder->forward(in, enc);
        return enc;
    }
    int frames(const std::vector<float> & enc) const { return int(enc.size() / s.p.dec_embd); }
    Tokens decode(const std::vector<std::vector<float>> & enc) {
        std::vector<const float *> ptr;
        std::vector<int> n;
        for (const std::vector<float> & e : enc) {
            ptr.push_back(e.data());
            n.push_back(frames(e));
        }
        return decoder->greedy(ptr, n);
    }
};

// Utterances of several lengths in one batch, in both orders, against each alone: on the
// encoder's output and on the tokens, which are returned. `worst`: the largest relative
// difference of an encoder output.
static Tokens batch_against_alone(Networks & net, const std::vector<std::vector<float>> & pcm, double * worst) {
    std::vector<std::vector<float>> enc;
    Tokens tokens;
    for (const std::vector<float> & a : pcm) {
        enc.push_back(net.encode({a})[0]);
        CHECK(net.frames(enc.back()) == net.s.p.enc_frames(int64_t(a.size() / net.s.p.hop_length)));
        tokens.push_back(net.decode({enc.back()})[0]);
    }
    *worst = 0;
    const std::vector<std::vector<float>> together = net.encode(pcm);
    for (size_t i = 0; i < pcm.size(); ++i) *worst = std::max(*worst, rel_diff(together[i], enc[i]));
    CHECK(net.decode(together) == tokens);
    const std::vector<std::vector<float>> reversed = net.encode({pcm.rbegin(), pcm.rend()});
    CHECK(net.decode(reversed) == Tokens(tokens.rbegin(), tokens.rend()));
    return tokens;
}

// Transcripts at different steps of the search: utterance 1 joins a high slot while 0 is
// under way (the step then computes the empty slots between), 0 stands still for a few
// steps, 2 is given up, and 0 comes again in the slot 2 left. Each must give `alone`.
static void test_staggered_once(Networks & net, const std::vector<std::vector<float>> & enc, const Tokens & alone) {
    Decoder & dec = *net.decoder;
    std::vector<int> utterance(Networks::kSlots, -1); // by slot: whose transcript it is, -1 when free
    size_t ended = 0;
    const auto join = [&](int slot, size_t i) {
        CHECK(!dec.join(slot, enc[i].data(), net.frames(enc[i])));
        utterance[size_t(slot)] = int(i);
    };
    const auto step = [&](int resting) { // every slot in use but `resting`; false when there is none
        std::vector<int> slots;
        for (int s = 0; s < Networks::kSlots; ++s) {
            if (utterance[size_t(s)] >= 0 && s != resting) slots.push_back(s);
        }
        const std::vector<bool> done = dec.step(slots);
        CHECK(done.size() == slots.size());
        for (size_t k = 0; k < slots.size(); ++k) {
            if (!done[k]) continue;
            int & i = utterance[size_t(slots[k])];
            CHECK(dec.tokens(slots[k]) == alone[size_t(i)]);
            i = -1;
            ++ended;
        }
        return !slots.empty();
    };
    join(1, 0);
    for (int n = 0; n < 3; ++n) step(-1);
    join(6, 1);
    join(2, 2);
    for (int n = 0; n < 3; ++n) step(1);
    CHECK(ended == 0); // the transcripts are long enough for all this to happen
    dec.leave(2);
    utterance[2] = -1;
    join(2, 0);
    while (step(-1)) {}
    CHECK(ended == 3);
    check_throws("holds no transcript", [&] { dec.step({1}); });
}

// each utterance in each part: a wrong key or value does not change every transcript
static void test_staggered(Networks & net, std::vector<std::vector<float>> enc, Tokens alone) {
    for (size_t i = 0; i < enc.size(); ++i) {
        test_staggered_once(net, enc, alone);
        std::rotate(enc.begin(), enc.begin() + 1, enc.end());
        std::rotate(alone.begin(), alone.begin() + 1, alone.end());
    }
}

static std::vector<std::string> transcribe(const Model & model, const std::vector<std::vector<float>> & pcm) {
    PipelineRunner runner(model);
    runner.start();
    Client client(runner);
    std::vector<std::string> ids, texts;
    for (const std::vector<float> & a : pcm) { // all in flight: they meet in batches
        OmniRequest request;
        request.inputs.pcm = a;
        ids.push_back(client.submit(request));
    }
    for (const std::string & id : ids) {
        std::string text;
        for (;;) {
            const StreamItem item = client.recv(id);
            if (!item.error.empty()) std::fprintf(stderr, "%s\n", item.error.c_str());
            CHECK(item.error.empty());
            text += item.data.text;
            if (item.done) break;
        }
        texts.push_back(text);
    }
    runner.stop();
    return texts;
}

static void test_tiny_model(const fs::path & dir, bool bf16) {
    const std::string path = write_tiny_checkpoint(dir / (bf16 ? "cohere_tiny_bf16" : "cohere_tiny_f32"), bf16);
    init_backends();
    const ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu);
    Networks net(path, cpu);
    CHECK(net.s.p.sub_bins() == 2 && net.s.p.enc_frames(100) == 13 && net.s.p.enc_frames(1) == 1);
    CHECK(net.s.p.max_mel_frames == 500);
    CHECK(net.s.prompt == (std::vector<int32_t>{5, 6, 7, 8, 9}));
    // the products stay in the file's type; what is added or convolved is float32
    const ggml_type stored = bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    CHECK(net.s.enc.layers[0].qkv->type == stored && net.s.dec.layers[0].qkv->type == stored && net.s.dec.embed->type == stored);
    CHECK(net.s.enc.layers[0].out_b->type == GGML_TYPE_F32 && net.s.enc.final_norm->type == GGML_TYPE_F32);

    // control tokens are not text, "▁" starts a word, <0xHH> pieces are bytes of a character
    CHECK(net.decoder->detokenize({10, 11, 0, 1, 2, 4, 12, 13, 14, 15, 16, 3, 99, -1}) == "thea b, to\xC3\xA9");
    CHECK(net.decoder->detokenize({4, 3}).empty());

    // 100, 37 and 42 mel frames. The shorter ones are 19 and 21 frames after the first
    // stride-2 stage: where a length is odd, the next stage's last frame reads one frame past
    // the utterance, which the masks must have zeroed.
    const std::vector<std::vector<float>> pcm = {test_signal(16000, 300.0f, 1), test_signal(5920, 900.0f, 2),
                                                 test_signal(6720, 1500.0f, 3)};
    double diff = 0;
    const Tokens tokens = batch_against_alone(net, pcm, &diff);
    std::printf("cohere (tiny, %s): a padded batch against each utterance alone, relative error up to %.1e; %zu, %zu and %zu tokens\n",
                bf16 ? "bf16" : "f32", diff, tokens[0].size(), tokens[1].size(), tokens[2].size());
    // a product with a bf16 weight rounds what it multiplies to 8 bits of mantissa
    CHECK(diff < (bf16 ? 5e-2 : 1e-4));
    CHECK(tokens[0] != tokens[1] && tokens[1] != tokens[2]); // the decoder hears the utterance
    // some transcripts end with the end token, some at the longest a transcript may be
    const size_t most = size_t(kMaxLength - kPromptTokens);
    CHECK(tokens[0].size() < most && tokens[1].size() < most && tokens[2].size() == most);

    std::vector<std::vector<float>> enc;
    for (const std::vector<float> & a : pcm) enc.push_back(net.encode({a})[0]);
    test_staggered(net, enc, tokens);

    // the same weights from a GGUF give the same frames and tokens, to the bit
    {
        Networks gguf(write_tiny_gguf(path, /*q8 =*/ false), cpu);
        CHECK(gguf.s.prompt == net.s.prompt && gguf.s.p.max_mel_frames == net.s.p.max_mel_frames);
        for (size_t i = 0; i < pcm.size(); ++i) CHECK(gguf.encode({pcm[i]})[0] == enc[i]);
        CHECK(gguf.decode(enc) == tokens);
    }
    // Quantized, about the same frames. The feed-forwards' last products are among the
    // quantized ones, and their weights are halved at load.
    {
        Networks gguf(write_tiny_gguf(path, /*q8 =*/ true), cpu);
        CHECK(gguf.s.enc.layers[0].ff1.down_w->type == GGML_TYPE_Q8_0 && gguf.s.dec.layers[0].out->type == GGML_TYPE_Q8_0);
        double worst = 0;
        for (size_t i = 0; i < pcm.size(); ++i) worst = std::max(worst, rel_diff(gguf.encode({pcm[i]})[0], enc[i]));
        std::printf("cohere (tiny, %s): q8_0 products against the file's type, relative error up to %.1e\n", bf16 ? "bf16" : "f32", worst);
        CHECK(worst > 0 && worst < 5e-2);
        CHECK(!gguf.decode({enc[0]})[0].empty());
    }

    // the 500 mel frames the model takes are 63 encoder frames
    const std::vector<float> too_long(size_t(64 * net.s.p.dec_embd), 0.0f);
    check_throws("encoder frames, the decoder takes 1 to 63", [&] { net.decoder->join(0, too_long.data(), 64); });

    // the pipeline gives the text of the networks called directly; too short an utterance gives none
    LoadOptions opts;
    opts.device = "CPU";
    const auto model = load_model(path, opts);
    CHECK(std::string(model->arch()) == "cohere-transcribe-2-asr-offline");
    std::vector<std::vector<float>> requests = pcm;
    requests.push_back(std::vector<float>(200, 0.1f));
    requests.insert(requests.end(), pcm.begin(), pcm.end());
    const std::vector<std::string> texts = transcribe(*model, requests);
    for (size_t i = 0; i < pcm.size(); ++i) {
        const std::string want = net.decoder->detokenize(tokens[i]);
        CHECK(!want.empty());
        CHECK(texts[i] == want && texts[pcm.size() + 1 + i] == want);
    }
    CHECK(texts[pcm.size()].empty());
}

// Variants that would load and compute garbage.
static void test_refused(const fs::path & dir) {
    const std::string path = write_tiny_checkpoint(dir / "cohere_tiny_refused", false);
    LoadOptions opts;
    opts.device = "CPU";
    const auto refuses = [&](const std::string & from, const std::string & to, const std::string & why) {
        std::string config = tiny_config();
        const size_t at = config.find(from);
        CHECK(at != std::string::npos);
        std::ofstream(fs::path(path) / "config.json") << config.replace(at, from.size(), to);
        check_throws(why, [&] { load_model(path, opts); });
    };
    refuses(R"("qk_norm": true)", R"("qk_norm": false)", "encoder_config.qk_norm = false");
    refuses(R"("tie_word_embeddings": true)", R"("tie_word_embeddings": false)", "tie_word_embeddings");
    refuses(R"("feed_forward_residual_scale": 0.5)", R"("feed_forward_residual_scale": 1.0)", "feed_forward_residual_scale");
    refuses(R"("rope_type": "default")", R"("rope_type": "linear")", "rotary");
    refuses(R"("num_mel_bins": 16)", R"("num_mel_bins": 80)", "num_mel_bins = 80");
    refuses(R"("encoder_hidden_size": 16)", R"("encoder_hidden_size": 32)", "encoder_hidden_size = 32");
    refuses(R"("num_key_value_heads": 2)", R"("num_key_value_heads": 3)", "key/value heads");
    refuses(R"("vocab_size": 24)", R"("vocab_size": 25)", "tokenizer has 24");
    // a GGUF of llama.cpp's, which has the checkpoint's model_type as its architecture and another schema
    std::ofstream(fs::path(path) / "config.json") << tiny_config();
    const std::string other = write_tiny_gguf(path, /*q8 =*/ false, "cohere_asr_v2");
    check_throws("cohere_asr_v2", [&] { load_model(other, opts); });
}

//
// a real checkpoint
//

#ifdef VWEDJAT_TEST_HAS_WAV
// The GPU of the tests that run the model, nullptr to skip them: the device
// VWEDJAT_TEST_COHERE_DEVICE names, else the first GPU.
static const char * model_test_device() {
    init_backends();
    const auto is_gpu = [](ggml_backend_dev_t dev) {
        const auto type = ggml_backend_dev_type(dev);
        return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    };
    if (const char * name = std::getenv("VWEDJAT_TEST_COHERE_DEVICE")) {
        return is_gpu(find_device(name)) ? name : nullptr; // an unknown name throws
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (is_gpu(dev)) return ggml_backend_dev_name(dev);
    }
    return nullptr;
}
#endif

// The converter's GGUF against the folder it was made of, without running the model.
static void test_formats_agree() {
    const char * gguf_path = std::getenv("VWEDJAT_TEST_COHERE_GGUF");
    const char * st_path   = std::getenv("VWEDJAT_TEST_COHERE");
    if (!gguf_path || !st_path || !fs::is_directory(st_path)) {
        std::printf("skipped the format comparison (set VWEDJAT_TEST_COHERE_GGUF, and VWEDJAT_TEST_COHERE to the folder)\n");
        return;
    }
    const auto gguf = ModelLoader::open(gguf_path), st = ModelLoader::open(st_path);
    Shared a, b;
    std::unique_ptr<Weights> none;
    load(*gguf, nullptr, a, none);
    load(*st, nullptr, b, none);
    static_assert(std::is_trivially_copyable<Params>::value && sizeof(Params) % 4 == 0, "compared as bytes");
    CHECK(std::memcmp(&a.p, &b.p, sizeof(Params)) == 0);
    CHECK(gguf->get_str_array({"cohere-transcribe-2.tokenizer.vocab", nullptr}) == st->get_str_array({nullptr, "tokenizer.json:model.vocab"}));

    size_t quantized = 0;
    for (const TensorInfo & t : gguf->tensors()) {
        const std::vector<float> got = gguf->read_host(t.name, t.shape), want = st->read_host(t.name, t.shape);
        if (t.type != GGML_TYPE_Q8_0) {
            CHECK(got == want);
            continue;
        }
        ++quantized;
        for (size_t at = 0; at < want.size(); at += 32) { // half a step of 1/127 of the block's largest value, and a float16's rounding
            float most = 0;
            for (size_t i = at; i < at + 32; ++i) most = std::max(most, std::fabs(want[i]));
            for (size_t i = at; i < at + 32; ++i) CHECK(std::fabs(got[i] - want[i]) <= most / 127.0f * 0.57f + 1e-5f);
        }
    }
    std::printf("cohere: %zu weights match across GGUF and safetensors, %zu of them within Q8_0 rounding\n", gguf->tensors().size(), quantized);
}

static void test_checkpoint() {
    const char * path = std::getenv("VWEDJAT_TEST_COHERE");
    const char * wav  = std::getenv("VWEDJAT_TEST_COHERE_WAV");
    if (!path || !wav) {
        std::printf("skipped the Cohere checkpoint (set VWEDJAT_TEST_COHERE and VWEDJAT_TEST_COHERE_WAV)\n");
        return;
    }
#ifdef VWEDJAT_TEST_HAS_WAV
    const char * device = model_test_device();
    if (!device) {
        std::printf("skipped the tests that run the model: no GPU (they take minutes on a CPU)\n");
        return;
    }
    std::printf("the model runs on %s\n", device);
    std::ifstream file(wav, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());
    CHECK(audio.sample_rate == 16000);
    const std::vector<float> & a = audio.samples;
    std::vector<std::vector<float>> pcm = {a};
    pcm.emplace_back(a.begin(), a.begin() + std::ptrdiff_t(a.size() * 2 / 3 + 777));
    pcm.emplace_back(a.begin() + std::ptrdiff_t(a.size() / 3), a.end());

    std::vector<std::string> direct;
    {
        Networks net(path, find_device(device));
        double diff = 0;
        const Tokens tokens = batch_against_alone(net, pcm, &diff);
        // bf16 weights round the activations: no bound holds on the frames, the tokens are the check
        std::printf("cohere: a padded batch against each utterance alone, relative error up to %.1e; %zu, %zu and %zu tokens equal\n",
                    diff, tokens[0].size(), tokens[1].size(), tokens[2].size());
        std::vector<std::vector<float>> enc;
        for (const std::vector<float> & x : pcm) enc.push_back(net.encode({x})[0]);
        test_staggered(net, enc, tokens);
        for (const std::vector<int32_t> & t : tokens) direct.push_back(net.decoder->detokenize(t));
    }
    LoadOptions opts;
    opts.device = device;
    const auto model = load_model(path, opts);
    const std::vector<std::string> texts = transcribe(*model, pcm);
    std::printf("cohere: %s\n", texts[0].c_str());
    CHECK(!texts[0].empty());
    CHECK(texts == direct);
    if (const char * expected = std::getenv("VWEDJAT_TEST_COHERE_TEXT")) {
        if (texts[0] != expected) std::fprintf(stderr, "expected: %s\n", expected);
        CHECK(texts[0] == expected);
    }
#else
    std::printf("skipped the transcription (built without the server's WAV reader)\n");
#endif
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";
    test_tiny_model(dir, /*bf16 =*/ false);
    test_tiny_model(dir, /*bf16 =*/ true);
    test_refused(dir);
    test_formats_agree();
    test_checkpoint();
    std::printf("test_cohere: ok\n");
    return 0;
}
