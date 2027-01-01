// Cohere Transcribe 2.
//
// Always: the features, the text of tokens, and the whole pipeline on a tiny checkpoint of
// random weights, on the CPU: a request's transcript must not depend on what runs with it.
//
// With the real checkpoint (https://huggingface.co/CohereLabs/cohere-transcribe-2.0):
//   VWEDJAT_TEST_COHERE=<its folder, with tests/samples.json and tests/audio/>
//   VWEDJAT_TEST_DEVICE=<device>   (default: the first GPU; skipped without one)
// Its samples.json has the greedy transcripts of Transformers in float32, two clips per
// language: each must come out the same, alone and in batches.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#ifdef VWEDJAT_TEST_HAS_WAV
#include "serve/audio/audio.hpp"

#include <nlohmann/json.hpp>
#endif

#include <gguf.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace vwedjat;
namespace ct = cohere_transcribe_2;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::_Exit(1);                                                         \
        }                                                                          \
    } while (0)

static bool throws(const std::function<void()> & f, const std::string & what) {
    try {
        f();
    } catch (const std::exception & e) {
        if (std::string(e.what()).find(what) != std::string::npos) return true;
        std::fprintf(stderr, "unexpected message: %s\n", e.what());
    }
    return false;
}

//
// a tiny checkpoint
//

constexpr int kVocab = 64, kEos = 3, kStart = 40, kMaxLength = 24, kPrompt = 6;

static void write_tiny(const fs::path & dir, const std::string & hidden_act = "silu") {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << R"({"model_type": "cohere_asr_v2", "tie_word_embeddings": true, "eos_token_id": 3, "decoder_start_token_id": 40,
        "encoder_config": {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 48,
            "hidden_act": ")" << hidden_act << R"(", "attention_bias": false, "mlp_bias": true, "rms_norm_eps": 1e-9,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "convolution_bias": true, "conv_kernel_size": 5,
            "subsampling_factor": 8, "subsampling_conv_channels": 8, "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_mel_bins": 16, "attention_output_bias": true, "feed_forward_residual_scale": 0.5, "qk_norm": true, "subsampling_act": "silu"},
        "decoder_config": {"vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48, "hidden_act": "silu", "rms_norm_eps": 1e-9,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "attention_bias": false, "mlp_bias": false}})";
    std::ofstream(dir / "processor_config.json") << R"({"feature_extractor": {"feature_size": 16, "sampling_rate": 16000, "n_fft": 512,
        "win_length": 400, "hop_length": 160, "preemphasis": 0.97, "dither": 1e-05, "max_audio_clip_s": 4},
        "prompt_slots": {"language": {"values": ["en", "vi"]}}})";
    std::ofstream(dir / "generation_config.json") << R"({"max_length": 24})";

    // ids 0-15 special, then one word per token
    const char * const special[16] = {"<unk>", "<s>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>",
                                      "<|startofcontext|>", "<|unklang|>", "<|en|>", "<|vi|>", "<|a|>", "<|b|>", "<|c|>", "<|d|>", "<|e|>"};
    std::ofstream tok(dir / "tokenizer.json");
    tok << R"({"added_tokens": [)";
    for (int i = 0; i < 16; ++i) tok << (i ? "," : "") << R"({"id": )" << i << R"(, "content": ")" << special[i] << R"(", "special": true})";
    tok << R"(], "model": {"vocab": {)";
    for (int i = 0; i < kVocab; ++i) {
        const std::string piece = i < 16 ? special[i] : i == kStart ? "\xE2\x96\x81" : "\xE2\x96\x81w" + std::to_string(i);
        tok << (i ? "," : "") << '"' << piece << R"(": )" << i;
    }
    tok << "}}}";

    std::vector<std::pair<std::string, std::vector<int64_t>>> tensors; // shapes as safetensors has them, outermost first
    const auto add = [&](const std::string & name, std::vector<int64_t> shape) { tensors.emplace_back(name, std::move(shape)); };
    const auto with_bias = [&](const std::string & name, std::vector<int64_t> shape) {
        const int64_t out = shape[0];
        add(name + ".weight", std::move(shape));
        add(name + ".bias", {out});
    };
    with_bias("encoder.pre_encode.conv.0", {8, 1, 3, 3});
    for (const char * dw : {"2", "5"}) with_bias(std::string("encoder.pre_encode.conv.") + dw, {8, 1, 3, 3});
    for (const char * pw : {"3", "6"}) with_bias(std::string("encoder.pre_encode.conv.") + pw, {8, 8, 1, 1});
    with_bias("encoder.pre_encode.out", {32, 16});
    for (int l = 0; l < 2; ++l) {
        const std::string n = "encoder.layers." + std::to_string(l) + ".";
        for (const char * norm : {"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"}) add(n + norm + ".weight", {32});
        for (const char * ff : {"feed_forward1.", "feed_forward2."}) {
            with_bias(n + ff + "gate_proj", {48, 32});
            with_bias(n + ff + "up_proj", {48, 32});
            with_bias(n + ff + "down_proj", {32, 48});
        }
        for (const char * p : {"q", "k", "v"}) add(n + "self_attn.linear_" + p + ".weight", {32, 32});
        with_bias(n + "self_attn.linear_out", {32, 32});
        for (const char * p : {"q", "k"}) add(n + "self_attn." + p + "_norm.weight", {16});
        with_bias(n + "conv.pointwise_conv1", {64, 32, 1});
        with_bias(n + "conv.depthwise_conv", {32, 1, 5});
        with_bias(n + "conv.pointwise_conv2", {32, 32, 1});
        for (const char * p : {"weight", "bias", "running_mean", "running_var"}) add(n + "conv.batch_norm." + p, {32});
    }
    add("encoder.final_norm.weight", {32});
    const std::string dec = "transf_decoder._decoder.";
    add(dec + "embedding.token_embedding.weight", {kVocab, 32});
    add(dec + "encoder_bridge.weight", {32, 32});
    add(dec + "final_norm.weight", {32});
    for (int l = 0; l < 2; ++l) {
        const std::string n = dec + "layers." + std::to_string(l) + ".";
        for (const char * norm : {"self_norm", "cross_norm", "ffn_norm"}) add(n + norm + ".weight", {32});
        for (const char * att : {"self_attention.", "cross_attention."}) {
            const int64_t kv = std::strcmp(att, "self_attention.") == 0 ? 16 : 32;
            add(n + att + "q_proj.weight", {32, 32});
            add(n + att + "k_proj.weight", {kv, 32});
            add(n + att + "v_proj.weight", {kv, 32});
            add(n + att + "o_proj.weight", {32, 32});
            for (const char * p : {"q", "k"}) add(n + att + p + "_norm.weight", {8});
        }
        add(n + "ffn.gate_proj.weight", {48, 32});
        add(n + "ffn.up_proj.weight", {48, 32});
        add(n + "ffn.down_proj.weight", {32, 48});
    }
    add("aux_ctc.unused.weight", {4});

    // Sharp and strong cross-attention: the transcripts then follow the audio, and with this
    // seed some end with EOS and others at max_length.
    std::mt19937 gen(11);
    std::string header = "{";
    std::vector<float> data;
    for (const auto & [name, shape] : tensors) {
        const size_t begin = data.size() * 4;
        int64_t n = 1;
        std::string dims;
        for (int64_t s : shape) {
            n *= s;
            dims += (dims.empty() ? "" : ",") + std::to_string(s);
        }
        const bool norm     = name.find("norm") != std::string::npos && name.find("bias") == std::string::npos && name.find("mean") == std::string::npos;
        const bool from_enc = name.find("cross_attention.o_proj") != std::string::npos;
        for (int64_t i = 0; i < n; ++i) {
            const float u = float(gen() >> 8) / float(1 << 24); // [0, 1)
            const bool sharp = name.find("cross_attention.q_norm") != std::string::npos || name.find("cross_attention.k_norm") != std::string::npos;
            data.push_back(norm ? (0.5f + u) * (sharp ? 4.0f : 1.0f) : (u - 0.5f) * (from_enc ? 10.0f : 0.8f));
        }
        header += (header.size() > 1 ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + dims + "],\"data_offsets\":[" +
                  std::to_string(begin) + "," + std::to_string(data.size() * 4) + "]}";
    }
    header += "}";
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
    out << header;
    out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size() * 4));
}

// The tiny checkpoint as llama.cpp's converter writes it: the decoder and the tokenizer in one
// GGUF file, the encoder in another; the matrices F32 or Q8_0.
static void write_tiny_gguf(const fs::path & from, const fs::path & dir, ggml_type type) {
    fs::create_directories(dir);
    auto ml = ModelLoader::open(from.string());
    const auto read = [&](const std::string & name, const std::vector<int64_t> & shape) { return ModelLoader::open(from.string())->read_host(name, shape); };
    struct File {
        gguf_context * g   = gguf_init_empty();
        ggml_context * ctx = ggml_init({size_t(16) << 20, nullptr, false});
        ~File() {
            gguf_free(g);
            ggml_free(ctx);
        }
    } dec, enc;
    const auto add = [&](File & f, const std::string & name, const std::vector<int64_t> & shape, const std::vector<float> & x) {
        // a quantized row is whole blocks: llama.cpp leaves a matrix with other rows as it is, too
        const bool fits = shape.size() == 2 && name.find("conv_dw") == std::string::npos && shape[0] % ggml_blck_size(type) == 0;
        ggml_tensor * t = ggml_new_tensor(f.ctx, fits ? type : GGML_TYPE_F32, int(shape.size()), shape.data());
        ggml_set_name(t, name.c_str());
        if (t->type == GGML_TYPE_F32) std::memcpy(t->data, x.data(), ggml_nbytes(t));
        else ggml_quantize_chunk(t->type, x.data(), t->data, 0, t->ne[1], t->ne[0], nullptr);
        gguf_add_tensor(f.g, t);
    };
    const std::pair<std::regex, std::string> rules[] = {
        {std::regex(R"(^transf_decoder\._decoder\.embedding\.token_embedding\.)"), "token_embd."},
        {std::regex(R"(^transf_decoder\._decoder\.final_norm\.)"), "output_norm."},
        {std::regex(R"(^transf_decoder\._decoder\.encoder_bridge\.)"), "mm.a.fc."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.self_norm\.)"), "blk.$1.attn_norm."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.cross_norm\.)"), "dec.blk.$1.cross_attn_norm."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.self_attention\.o_proj\.)"), "blk.$1.attn_output."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.self_attention\.([qk])_norm\.)"), "blk.$1.attn_$2_norm."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.self_attention\.([qkv])_proj\.)"), "blk.$1.attn_$2."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.cross_attention\.([qk])_norm\.)"), "dec.blk.$1.cross_attn_$2_norm."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.cross_attention\.([qkvo])_proj\.)"), "dec.blk.$1.cross_attn_$2."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.ffn_norm\.)"), "blk.$1.ffn_norm."},
        {std::regex(R"(^transf_decoder\._decoder\.layers\.(\d+)\.ffn\.(up|gate|down)_proj\.)"), "blk.$1.ffn_$2."},
        {std::regex(R"(^encoder\.pre_encode\.conv\.)"), "a.conv1d."},
        {std::regex(R"(^encoder\.pre_encode\.out\.)"), "a.pre_encode.out."},
        {std::regex(R"(^encoder\.final_norm\.)"), "a.post_ln."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.feed_forward1\.(up|gate|down)_proj\.)"), "a.blk.$1.ffn_$2."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.feed_forward2\.(up|gate|down)_proj\.)"), "a.blk.$1.ffn_$2_1."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.norm_feed_forward1\.)"), "a.blk.$1.ffn_norm."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.norm_feed_forward2\.)"), "a.blk.$1.ffn_norm_1."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.norm_self_att\.)"), "a.blk.$1.ln1."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.self_attn\.([qk])_norm\.)"), "a.blk.$1.attn_$2_norm."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.self_attn\.linear_(q|k|v|out)\.)"), "a.blk.$1.attn_$2."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.norm_conv\.)"), "a.blk.$1.norm_conv."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.conv\.pointwise_conv([12])\.)"), "a.blk.$1.conv_pw$2."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.conv\.depthwise_conv\.)"), "a.blk.$1.conv_dw."},
        {std::regex(R"(^encoder\.layers\.(\d+)\.conv\.batch_norm\.)"), "a.blk.$1.conv_norm."},
    };
    for (const TensorInfo & t : ml->tensors()) {
        if (t.name.rfind("aux_ctc", 0) == 0 || t.name.find("running_") != std::string::npos) continue;
        std::vector<float>   x     = read(t.name, t.shape);
        std::vector<int64_t> shape = t.shape;
        if (const size_t at = t.name.find("batch_norm."); at != std::string::npos) { // the statistics go into the weight and the bias
            const std::string  n    = t.name.substr(0, at + 11);
            std::vector<float> w    = read(n + "weight", t.shape);
            const std::vector<float> mean = read(n + "running_mean", t.shape), var = read(n + "running_var", t.shape);
            for (size_t i = 0; i < w.size(); ++i) w[i] /= std::sqrt(var[i] + 1e-5f);
            for (size_t i = 0; i < x.size(); ++i) x[i] = t.name.find("bias") != std::string::npos ? x[i] - mean[i] * w[i] : w[i];
        }
        if (t.name.find("pointwise_conv") != std::string::npos && shape.size() == 3) shape.erase(shape.begin());
        std::string name = t.name;
        for (const auto & [pattern, to] : rules) name = std::regex_replace(name, pattern, to);
        CHECK(name != t.name);
        add(name.rfind("a.", 0) == 0 || name.rfind("mm.", 0) == 0 ? enc : dec, name, shape, x);
    }
    const std::string d = "cohere_asr_v2.", a = "clip.audio.";
    gguf_set_val_str(dec.g, "general.architecture", "cohere_asr_v2");
    const std::pair<std::string, uint32_t> dec_u32[] = {{d + "embedding_length", 32}, {d + "block_count", 2}, {d + "attention.head_count", 4},
        {d + "attention.head_count_kv", 2}, {d + "attention.key_length", 8}, {d + "feed_forward_length", 48}, {d + "decoder_start_token_id", kStart},
        {"tokenizer.ggml.eos_token_id", kEos}};
    for (const auto & [k, v] : dec_u32) gguf_set_val_u32(dec.g, k.c_str(), v);
    gguf_set_val_f32(dec.g, (d + "attention.layer_norm_rms_epsilon").c_str(), 1e-9f);
    gguf_set_val_f32(dec.g, (d + "rope.freq_base").c_str(), 10000.0f);
    const std::vector<std::string> vocab = ml->get_str_array({nullptr, "tokenizer.json:model.vocab"});
    std::vector<const char *> tokens;
    std::vector<int32_t>      types;
    for (size_t i = 0; i < vocab.size(); ++i) {
        tokens.push_back(vocab[i].c_str());
        types.push_back(i < 16 ? 3 : 1);
    }
    gguf_set_arr_str(dec.g, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(dec.g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    const char * languages[] = {"en", "vi"};
    gguf_set_arr_str(dec.g, "general.languages", languages, 2);
    gguf_set_val_str(enc.g, "general.architecture", "clip");
    gguf_set_val_str(enc.g, "clip.projector_type", "cohere_asr_v2");
    const std::pair<std::string, uint32_t> enc_u32[] = {{a + "subsampling_factor", 8}, {a + "num_mel_bins", 16}, {a + "embedding_length", 32},
        {a + "block_count", 2}, {a + "attention.head_count", 2}, {a + "feed_forward_length", 48}, {a + "conv_kernel_size", 5}};
    for (const auto & [k, v] : enc_u32) gguf_set_val_u32(enc.g, k.c_str(), v);
    gguf_set_val_f32(enc.g, (a + "attention.layer_norm_epsilon").c_str(), 1e-9f);
    CHECK(gguf_write_to_file(dec.g, (dir / "tiny.gguf").string().c_str(), false));
    CHECK(gguf_write_to_file(enc.g, (dir / "mmproj-tiny.gguf").string().c_str(), false));
}

// noise and tones, another for each seed
static std::vector<float> sound(size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) {
        const float noise = float(gen() >> 8) / float(1 << 24) - 0.5f;
        x[i] = 0.2f * std::sin(float(i) * 0.02f * float(1 + seed % 7)) * std::sin(float(i) * 0.0007f * float(1 + seed % 3)) + 0.1f * noise;
    }
    return x;
}

//
// features and text
//

// Against the feature extractor of Transformers 5.27.1 on the same samples: half digital
// silence, where the features are those of the dither.
static void test_fbank(const fs::path & tiny) {
    ct::Params p;
    p.n_mels     = 128;
    p.n_fft      = 512;
    p.win_length = 400;
    p.hop_length = 160;
    p.preemph    = 0.97f;
    p.dither     = 1e-5f;
    auto ml = ModelLoader::open(tiny.string()); // only to put the two matrices on the device
    const ct::FbankWeights w = ct::FbankWeights::declare(*ml, p);
    ml->ignore_prefix("");
    const auto weights = ml->load(find_device("CPU"));
    GraphRunner gr(weights->device());
    const auto features = [&](const std::vector<const std::vector<float> *> & pcm) {
        std::vector<int64_t> n;
        for (const auto * x : pcm) n.push_back(p.mel_frames(int64_t(x->size())));
        ggml_context * ctx = gr.begin();
        ct::GraphInputs in;
        ggml_tensor * out = ct::log_mel(ctx, p, w, in, pcm, n);
        ggml_set_output(out);
        ggml_cgraph * gf = gr.graph(out);
        gr.alloc(gf);
        in.upload();
        gr.compute(gf);
        std::vector<float> f(size_t(ggml_nelements(out)));
        ggml_backend_tensor_get(out, f.data(), 0, ggml_nbytes(out));
        return f;
    };
    std::vector<float> x(1610, 0.0f); // not a multiple of 16: the noise of the end is drawn twice
    for (int i = 800; i < 1610; ++i) x[size_t(i)] = float((i * 37) % 64 - 32) / 128.0f;
    const std::vector<float> f = features({&x});
    CHECK(f.size() == 10 * 128); // whole hops only
    const struct { int t; float v[4]; } want[] = {{0, {-0.98618f, -1.03309f, -1.07742f, -1.13211f}},
                                                  {4, {-0.786804f, -0.5508f, -0.306029f, 0.120634f}},
                                                  {9, {0.855647f, 0.979688f, 0.940984f, 0.861518f}}};
    const int bins[4] = {0, 31, 64, 127};
    for (const auto & at : want) {
        for (int k = 0; k < 4; ++k) {
            const float got = f[size_t(at.t * 128 + bins[k])];
            if (std::fabs(got - at.v[k]) > 2e-4f) std::fprintf(stderr, "frame %d bin %d: %f, expected %f\n", at.t, bins[k], double(got), double(at.v[k]));
            CHECK(std::fabs(got - at.v[k]) <= 2e-4f);
        }
    }
    // next to a longer one: the same, and zeros past its end
    const std::vector<float> longer = sound(3300, 5), both = features({&x, &longer});
    CHECK(both.size() == 2 * 20 * 128);
    for (size_t i = 0; i < 20 * 128; ++i) CHECK(std::fabs(both[i] - (i < f.size() ? f[i] : 0.0f)) <= 1e-5f);
}

static void test_text() {
    ct::Shared s;
    s.vocab   = {"<|x|>", "\xE2\x96\x81Xin", "\xE2\x96\x81", "ch\xC3\xA0o", "<0xE1>", "<0xBB>", "<0x87>", "<0x41>", ","};
    s.special = {true, false, false, false, false, false, false, false, false};
    const auto text = [&](const std::vector<int32_t> & tokens) {
        ct::Detokenizer d;
        std::string out;
        for (int32_t t : tokens) out += d.add(s, t);
        return out + d.finish();
    };
    CHECK(text({2, 1, 2, 3, 0, 8, 2}) == "Xin ch\xC3\xA0o,"); // no space around, no special token
    CHECK(text({1, 4, 5, 6, 3}) == "Xin\xE1\xBB\x87" "ch\xC3\xA0o");
    CHECK(text({4, 5, 6}) == "\xE1\xBB\x87");
    CHECK(text({7, 4, 5, 8}) == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD,"); // a run that is not UTF-8: every byte of it
    CHECK(text({}).empty() && text({2, 2}).empty());
    ct::Detokenizer d;
    CHECK(d.add(s, 1) == "Xin" && d.add(s, 4).empty() && d.add(s, 5).empty()); // held until the character is whole
    CHECK(d.add(s, 6).empty() && d.add(s, 8) == "\xE1\xBB\x87,");
    CHECK(throws([&] { d.add(s, 9); }, "outside the vocabulary"));
}

// Who owns a slot, when requests end, are cancelled between the stages, or all vanish at once
static void test_slots() {
    ct::SlotLedger slots(3);
    CHECK(slots.available() == 3);
    const auto a = slots.reserve(2);
    CHECK(a[0].slot == 0 && a[1].slot == 1 && slots.available() == 1);
    CHECK(throws([&] { slots.reserve(2); }, "1 are free"));
    slots.submitted(a[0].id, 7);
    slots.submitted(a[1].id, 8);
    { // the first was cancelled on its way: the claim of the second gives it back
        const auto lease = slots.claim(a[1].id);
        CHECK(lease.part == 8 && lease.slot == 1 && slots.available() == 2);
        CHECK(throws([&] { slots.claim(a[0].id); }, "out of order"));
        CHECK(throws([&] { slots.claim(a[1].id); }, "or twice"));
        slots.release(lease);
    }
    CHECK(slots.available() == 3);

    slots.drop(slots.reserve(2)); // an encoder that fails
    CHECK(slots.available() == 3);

    { // no slot is free and nobody comes to claim one: a ticket gives back the unclaimed, and only those
        const auto c = slots.reserve(3);
        const auto claimed = slots.claim(c[0].id);
        CHECK(slots.available() == 0);
        const auto lost = slots.ticket(); // cancelled too: it holds nothing
        auto t = slots.ticket();
        CHECK(t.slot < 0 && t.id > lost.id);
        t = slots.claim(t.id);
        CHECK(slots.available() == 1); // two are free, one is for the ticket
        CHECK(slots.seat(t) && t.slot == 1 && slots.available() == 1);
        slots.release(t);
        slots.release(claimed);
        CHECK(slots.available() == 3);
    }
    { // all slots are in use: a ticket waits, and the next free one is not the encoder's
        const auto c = slots.reserve(3);
        auto t = slots.ticket();
        std::vector<ct::SlotLedger::Lease> claimed;
        for (const auto & l : c) claimed.push_back(slots.claim(l.id));
        t = slots.claim(t.id);
        CHECK(!slots.seat(t) && slots.available() == 0);
        slots.release(claimed[2]);
        CHECK(slots.available() == 0 && throws([&] { slots.reserve(1); }, "0 are free"));
        CHECK(slots.seat(t) && t.slot == 2);
        slots.release(claimed[0]);
        CHECK(slots.available() == 1);
    }
}

//
// the tiny model
//

// What a request gives when it is alone: the words, one per token
using Texts = std::vector<std::string>;

static int words(const std::string & text) {
    std::istringstream in(text);
    std::string w;
    int n = 0;
    while (in >> w) ++n;
    return n;
}

static std::string transcript(Client & client, const std::string & id, std::string * error = nullptr) {
    std::string text;
    for (;;) {
        const StreamItem item = client.recv(id);
        text += item.data.text;
        if (!item.error.empty()) {
            if (error) *error = item.error;
            else std::fprintf(stderr, "request failed: %s\n", item.error.c_str());
            return text;
        }
        if (item.done) return text;
    }
}

static std::string submit(Client & client, const std::vector<float> & pcm, const std::string & language = "") {
    OmniRequest request;
    if (!language.empty()) request.params["language"] = language;
    const std::string id = client.open_session(std::move(request));
    StagePayload in;
    in.pcm = pcm;
    client.append_session(id, std::move(in));
    client.close_session(id);
    return id;
}

// The two stages by hand, as Stage runs them: which requests a step takes is then known.
class Stages {
public:
    Stages(const Model & model, int max_slots, int max_batch) : max_batch_(max_batch) {
        std::vector<StageConfig> stages = model.pipeline_config().stages;
        stages[1].params.max_slots      = max_slots;
        stages[1].params.max_batch_size = max_batch;
        encoder_   = model.create_model_runner(stages[0]);
        gate_      = stage_scheduler(model, stages[0]);
        runner_    = model.create_model_runner(stages[1]);
        scheduler_ = stage_scheduler(model, stages[1]);
    }
    // whether the encoder's scheduler lets a request through
    bool open() {
        const RequestId id = gate_->submit();
        CHECK(gate_->push_input(id, 16000, true));
        ScheduleBatch batch;
        const bool ran = gate_->next_batch(batch);
        gate_->commit(batch);
        gate_->cancel(id);
        return ran;
    }
    std::vector<StagePayload> encode(const std::vector<std::vector<float>> & pcm) {
        ScheduleBatch batch;
        std::vector<StagePayload> in;
        for (size_t i = 0; i < pcm.size(); ++i) {
            batch.items.push_back({RequestId(i), int(i), Phase::Prefill, 0, int64_t(pcm[i].size())});
            in.emplace_back();
            in.back().pcm = pcm[i];
        }
        std::vector<StagePayload> out;
        for (ModelRunnerOutput & o : encoder_->run_batch(batch, in)) out.push_back(std::move(o.data));
        return out;
    }
    RequestId add(StagePayload encoded, bool close = true) {
        const RequestId id = scheduler_->submit();
        CHECK(id >= 0);
        const int64_t n = encoded.n_units();
        input_[id]  = std::move(encoded);
        slot_of[id] = scheduler_->find(id)->slot;
        CHECK(scheduler_->push_input(id, n, close));
        return id;
    }
    RequestId add(const std::vector<float> & pcm) { return add(std::move(encode({pcm})[0])); }
    void close(RequestId id) { CHECK(scheduler_->push_input(id, 0, true)); }
    void cancel(RequestId id) { CHECK(scheduler_->cancel(id)); }
    // one batch; false when nothing is ready
    bool step() {
        prefills = decodes = 0;
        ScheduleBatch batch;
        if (!scheduler_->next_batch(batch)) return false;
        CHECK(int(batch.items.size()) <= max_batch_);
        std::vector<StagePayload> inputs;
        for (const BatchItem & item : batch.items) {
            const bool prefill = item.phase == Phase::Prefill;
            (prefill ? prefills : decodes)++;
            inputs.push_back(prefill ? input_[item.id].take_front(item.n_units) : StagePayload{});
            if (prefill) CHECK(input_[item.id].empty()); // the lease at once
        }
        const std::vector<ModelRunnerOutput> out = runner_->run_batch(batch, inputs);
        CHECK(out.size() == batch.items.size());
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(out[i].id == batch.items[i].id);
            CHECK(!(out[i].finished && batch.items[i].phase == Phase::Prefill));
            text[out[i].id] += out[i].data.text;
            if (out[i].finished) CHECK(scheduler_->finish(out[i].id));
        }
        scheduler_->commit(batch);
        for (const Request & r : scheduler_->pop_done()) done.insert(r.id);
        return true;
    }
    int n_active() const { return int(scheduler_->n_active()); }

    int                              prefills = 0, decodes = 0; // of the last step
    std::map<RequestId, std::string> text;
    std::map<RequestId, int>         slot_of;
    std::set<RequestId>              done;

private:
    int                               max_batch_;
    std::unique_ptr<ModelRunner>      encoder_, runner_;
    std::unique_ptr<Scheduler>        gate_, scheduler_;
    std::map<RequestId, StagePayload> input_;
};

// What the model declares, and how its encoder groups requests
static void test_pipeline(const Model & model) {
    CHECK(std::string(model.arch()) == "cohere-transcribe-2" && model.task() == Task::ASR && model.sample_rate() == 16000);
    CHECK(to_strings(model.capabilities()) == std::vector<std::string>{"transcription"});
    const PipelineConfig config = model.pipeline_config();
    CHECK(config.audio_chunking.enabled && config.audio_chunking.max_audio_clip_s == 4.0);
    CHECK(config.stages.size() == 2 && config.stages[0].next == "decoder" && config.stages[1].next.empty());
    CHECK(std::string(stage_scheduler(model, config.stages[0])->name()) == "cohere_asr_encoder_simple_scheduler");
    CHECK(std::string(stage_scheduler(model, config.stages[1])->name()) == "cohere_asr_decoder_omni_scheduler");

    StageConfig stage = config.stages[0];
    stage.params.max_batch_size  = 4;
    stage.params.max_batch_units = 100000;
    const auto sched = stage_scheduler(model, stage);
    // in arrival order; 3 is longer than the model takes
    for (int64_t n : {30000, 20000, 32000, 64001, 1000, 32000}) CHECK(sched->push_input(sched->submit(), n, true));
    const auto next = [&] {
        std::vector<RequestId> ids;
        ScheduleBatch batch;
        if (sched->next_batch(batch)) {
            for (const BatchItem & item : batch.items) ids.push_back(item.id);
            sched->commit(batch);
        }
        return ids;
    };
    using Ids = std::vector<RequestId>;
    CHECK(next() == (Ids{0, 1, 2})); // 3 x 32000 fit the padded budget
    CHECK(next() == (Ids{3}));       // alone: it will fail
    CHECK(next() == (Ids{4, 5}));
    CHECK(next().empty());
}

static void test_tiny(const fs::path & dir) {
    write_tiny(dir / "tiny");
    LoadOptions cpu;
    cpu.device = "CPU";
    const auto model = load_model((dir / "tiny").string(), cpu);
    test_pipeline(*model);

    const int64_t lengths[] = {16000, 9000, 40000, 16000, 63999, 5000, 23000, 31000, 12345, 48000, 1000, 27000};
    std::vector<std::vector<float>> pcm;
    for (size_t i = 0; i < 12; ++i) pcm.push_back(sound(size_t(lengths[i]), unsigned(i + 1)));

    // the networks: a batch against each request alone
    auto ml = ModelLoader::open((dir / "tiny").string());
    ct::Shared s;
    std::unique_ptr<Weights> weights;
    ct::load(*ml, find_device("CPU"), s, weights);
    CHECK(ct::prompt(s, "") == (std::vector<int32_t>{kStart, 7, 4, 5, 6, 8}));
    CHECK(ct::prompt(s, "en").back() == 9 && ct::prompt(s, "vi").back() == 10);
    CHECK(throws([&] { ct::prompt(s, "fr"); }, "language 'fr' is not supported; the model takes en, vi"));
    // utterance i in slot i, or the slots given; -> the projected frames of each
    const auto encode = [&](ct::Encoder & encoder, const ct::EncodedFrames & to, const std::vector<size_t> & which, std::vector<int> slots) {
        std::vector<const std::vector<float> *> in;
        for (const size_t i : which) in.push_back(&pcm[i]);
        ct::Trace trace;
        encoder.trace = &trace;
        encoder.wait(encoder.submit(in, slots, to));
        const std::vector<float> & all = trace.at("projected");
        std::vector<std::vector<float>> out;
        size_t at = 0;
        for (const size_t i : which) {
            const size_t n = size_t(ct::Params::encoder_frames(lengths[i] / 160)) * 32;
            CHECK(at + n <= all.size());
            out.emplace_back(all.begin() + int64_t(at), all.begin() + int64_t(at + n));
            at += n;
        }
        CHECK(at == all.size());
        return out;
    };
    const auto frames = [&](size_t i) { return ct::Params::encoder_frames(lengths[i] / 160); };
    {
        const ct::EncodedFrames to(s.p, s.device, 12);
        ct::Encoder encoder(s);
        std::vector<size_t> all;
        std::vector<int>    slots;
        std::vector<std::vector<float>> enc;
        for (size_t i = 0; i < pcm.size(); ++i) {
            enc.push_back(encode(encoder, to, {i}, {int(i)})[0]);
            all.push_back(i);
            slots.push_back(int(i));
        }
        const std::vector<std::vector<float>> out = encode(encoder, to, all, slots);
        double worst = 0;
        for (size_t i = 0; i < pcm.size(); ++i) {
            for (size_t j = 0; j < enc[i].size(); ++j) worst = std::max(worst, double(std::fabs(out[i][j] - enc[i][j])));
        }
        std::printf("tiny encoder: 12 requests in a batch are within %.1e of alone\n", worst);
        CHECK(worst < 1e-4);
        CHECK(throws([&] { encoder.submit({&pcm[0]}, {0, 1}, to); }, "1 utterances and 2 slots"));
        const std::vector<float> short_one(319); // one frame has no variance
        CHECK(throws([&] { encoder.submit({&short_one}, {0}, to); }, "has no features"));
    }
    {
        // the K/V cache: a prompt at once gives the logits of its tokens one by one, also in
        // a slot that held a longer request, and next to one at another position
        GraphRunner gr(s.device);
        ct::CohereDecoderKVCachePool kv(s.p, s.device, 3);
        const ct::EncodedFrames to(s.p, s.device, 3);
        ct::Encoder encoder(s);
        ct::Decoder decoder(s, gr, kv);
        const auto begin = [&](int slot, size_t i) {
            encode(encoder, to, {i}, {slot});
            decoder.begin({{slot, frames(i)}}, to);
        };
        const auto near = [](const float * a, const float * b) {
            for (int v = 0; v < kVocab; ++v) {
                if (std::fabs(a[v] - b[v]) > 1e-3f) return false;
            }
            return true;
        };
        std::vector<float> whole, step, both;
        begin(2, 4);
        decoder.forward({2}, {{40, 7, 20, 21, 22, 23, 24, 25, 26}}, &step);
        begin(2, 1);
        begin(0, 2);
        CHECK(decoder.n_past(2) == 0);
        decoder.forward({2}, {{40, 30, 31, 32}}, &whole);
        begin(1, 1);
        for (int32_t t : {40, 30, 31}) decoder.forward({1}, {{t}}, &step);
        const std::vector<int32_t> best = decoder.forward({0, 1}, {{40}, {32}}, &both);
        for (size_t b = 0; b < 2; ++b) CHECK(best[b] == int32_t(std::max_element(&both[b * kVocab], &both[b * kVocab] + kVocab) - &both[b * kVocab]));
        CHECK(decoder.n_past(1) == 4 && decoder.n_past(0) == 1);
        CHECK(near(whole.data(), both.data() + kVocab));
        begin(2, 2);
        decoder.forward({2}, {{40}}, &step);
        CHECK(near(step.data(), both.data()));
        // a slot full of NaN, past what a request writes too: nothing of it reaches the next one
        for (const int group : {kv.kSelf, kv.kCross}) {
            for (int l = 0; l < 2; ++l) {
                for (ggml_tensor * t : {kv.state(group, l).k, kv.state(group, l).v}) {
                    const std::vector<ggml_fp16_t> bad(t->nb[3] / 2, ggml_fp32_to_fp16(NAN));
                    ggml_backend_tensor_set(t, bad.data(), 2 * t->nb[3], t->nb[3]);
                }
            }
        }
        begin(2, 2);
        for (int group : {kv.kSelf, kv.kCross}) {
            ggml_tensor * t = kv.state(group, 1).v;
            std::vector<ggml_fp16_t> now(t->nb[3] / 2);
            ggml_backend_tensor_get(t, now.data(), 2 * t->nb[3], t->nb[3]);
            for (const ggml_fp16_t v : now) CHECK(std::isfinite(ggml_fp16_to_fp32(v)));
        }
        decoder.forward({2}, {{40}}, &step);
        for (int v = 0; v < kVocab; ++v) CHECK(std::isfinite(step[size_t(v)]));
        CHECK(near(step.data(), both.data()));
        CHECK(throws([&] { decoder.forward({1, 1}, {{1}, {1}}, &step); }, "in the batch twice"));
        CHECK(throws([&] { decoder.forward({1}, {std::vector<int32_t>(size_t(kv.capacity(kv.kSelf)), 1)}, &step); }, "cannot take"));
        decoder.end(0);
        CHECK(throws([&] { decoder.forward({0}, {{40}}, &step); }, "has no source"));
        CHECK(throws([&] { decoder.begin({{0, s.p.max_encoder_frames() + 1}}, to); }, "encoder frames"));
    }

    // each request alone, through the whole pipeline
    Texts alone;
    {
        PipelineRunner runner(*model);
        runner.start();
        Client client(runner);
        int by_eos = 0, by_length = 0;
        for (const std::vector<float> & p : pcm) {
            alone.push_back(transcript(client, submit(client, p)));
            const int n = words(alone.back());
            CHECK(n <= kMaxLength - kPrompt);
            (n == kMaxLength - kPrompt ? by_length : by_eos)++;
        }
        std::printf("tiny model: %d transcripts end with EOS, %d at max_length, %zu different\n", by_eos, by_length,
                    std::set<std::string>(alone.begin(), alone.end()).size());
        std::fflush(stdout);
        CHECK(by_eos > 0 && by_length > 0);
        CHECK(std::set<std::string>(alone.begin(), alone.end()).size() >= 4);

        // nothing to transcribe: no text and no error. Too long: an error, for that request only
        CHECK(transcript(client, submit(client, {})).empty());
        CHECK(transcript(client, submit(client, std::vector<float>(100))).empty());
        std::string error;
        const std::string good = submit(client, pcm[0]), bad = submit(client, sound(4 * 16000 + 1, 1)), good2 = submit(client, pcm[1]);
        CHECK(transcript(client, bad, &error).empty() && error.find("the model takes at most 4 s") != std::string::npos);
        CHECK(transcript(client, good) == alone[0] && transcript(client, good2) == alone[1]);
    }

    // the language of the request is in its prompt, whoever it shares a batch or had the slot before
    CHECK(ct::find_language(s, "vi") == 1 && ct::find_language(s, "VI-vn") == 1 && ct::find_language(s, "en_US") == 0);
    CHECK(ct::find_language(s, "") == -1 && ct::find_language(s, "auto") == -1 && ct::find_language(s, "fr") == -1);
    {
        TaskEngineArgs args;
        args.asr.max_slots = 3;
        PipelineRunner runner(*model, args);
        runner.start();
        Client client(runner);
        const char * asked[] = {"vi", "", "en", "fr"};
        Texts vi, en;
        for (const std::vector<float> & p : pcm) {
            vi.push_back(transcript(client, submit(client, p, "vi-VN")));
            en.push_back(transcript(client, submit(client, p, "en")));
        }
        CHECK(vi != alone && en != alone && vi != en);
        std::vector<std::string> ids;
        for (size_t i = 0; i < 4 * pcm.size(); ++i) ids.push_back(submit(client, pcm[i / 4], asked[i % 4]));
        for (size_t i = 0; i < ids.size(); ++i) {
            CHECK(transcript(client, ids[i]) == (i % 4 == 0 ? vi : i % 4 == 2 ? en : alone)[i / 4]);
        }
    }

    // all at once, with fewer slots than requests, and more or fewer slots than a batch
    const int limits[][2] = {{16, 16}, {5, 3}, {2, 8}};
    for (const auto & limit : limits) {
        TaskEngineArgs args;
        args.asr.max_slots      = limit[0];
        args.asr.max_batch_size = limit[1];
        PipelineRunner runner(*model, args);
        runner.start();
        Client client(runner);
        std::vector<std::string> ids;
        for (const std::vector<float> & p : pcm) ids.push_back(submit(client, p));
        const std::string gone = submit(client, pcm[4]);
        client.abort(gone);
        for (size_t i = 0; i < ids.size(); ++i) CHECK(transcript(client, ids[i]) == alone[i]);
    }

    // Two pipelines on one model, each with its own slots; requests given up at every stage of
    // their way, all of them at the end; then the rest as if nothing had been there.
    {
        TaskEngineArgs args;
        args.asr.max_slots = 3;
        PipelineRunner one(*model, args), two(*model, args);
        one.start();
        two.start();
        Client c1(one), c2(two);
        for (int round = 0; round < 6; ++round) {
            std::vector<std::string> gone, kept;
            for (size_t i = 0; i < pcm.size(); ++i) (round < 4 && i % 2 ? kept : gone).push_back(submit(c1, pcm[i]));
            const std::string other = submit(c2, pcm[size_t(round)]);
            std::this_thread::sleep_for(std::chrono::milliseconds(round * 7));
            for (const std::string & id : gone) c1.abort(id);
            for (size_t k = 0; k < kept.size(); ++k) CHECK(transcript(c1, kept[k]) == alone[2 * k + 1]);
            CHECK(transcript(c2, other) == alone[size_t(round)]);
        }
        for (size_t i = 0; i < pcm.size(); ++i) CHECK(transcript(c1, submit(c1, pcm[i])) == alone[i]);
    }

    // a pipeline that stops with requests in every stage
    for (int k = 0; k < 4; ++k) {
        TaskEngineArgs args;
        args.asr.max_slots = 2;
        PipelineRunner runner(*model, args);
        runner.start();
        Client client(runner);
        for (const std::vector<float> & p : pcm) submit(client, p);
        std::this_thread::sleep_for(std::chrono::milliseconds(k * 15));
        runner.stop();
    }

    // requests that join while others decode
    {
        Stages stage(*model, /*max_slots=*/ 4, /*max_batch=*/ 3);
        std::deque<size_t> waiting;
        std::map<RequestId, size_t> which;
        for (size_t i = 0; i < pcm.size(); ++i) waiting.push_back(i);
        std::set<int> slots;
        int mixed = 0, steps = 0;
        size_t most = 0;
        for (;; ++steps) {
            if (steps % 2 == 0 && !waiting.empty() && stage.n_active() < 4) { // one more every other step
                const RequestId id = stage.add(pcm[waiting.front()]);
                which[id] = waiting.front();
                slots.insert(stage.slot_of[id]);
                waiting.pop_front();
            }
            most = std::max(most, size_t(stage.n_active()));
            const bool ran = stage.step();
            mixed += stage.prefills > 0 && stage.decodes > 0;
            if (!ran && waiting.empty()) break;
            CHECK(steps < 2000);
        }
        CHECK(stage.done.size() == pcm.size() && stage.n_active() == 0); // every one ended and gave its slot back
        CHECK(slots.size() == 4 && most == 4 && mixed > 0);
        for (const auto & [id, i] : which) CHECK(stage.text[id] == alone[i]);
    }

    // a cancelled request frees its slot, and leaves nothing to the next one there
    {
        Stages stage(*model, 2, 2);
        const RequestId first = stage.add(pcm[4]), other = stage.add(pcm[0]);
        for (int k = 0; k < 4; ++k) CHECK(stage.step());
        CHECK(!stage.open()); // the encoder waits for a slot
        stage.cancel(first);
        CHECK(stage.step() && stage.open()); // a step without it
        const RequestId second = stage.add(pcm[1]);
        CHECK(stage.slot_of[second] == stage.slot_of[first]);
        while (stage.step()) {}
        CHECK(stage.text[second] == alone[1] && stage.text[other] == alone[0] && stage.n_active() == 0);
    }

    // cancelled between the stages: the next request that arrives gives its slot back
    {
        Stages stage(*model, 2, 2);
        std::vector<StagePayload> encoded = stage.encode({pcm[4], pcm[1]});
        CHECK(!stage.open());
        const RequestId id = stage.add(std::move(encoded[1]));
        CHECK(stage.step() && stage.open());
        while (stage.step()) {}
        CHECK(stage.text[id] == alone[1]);
    }

    // all cancelled at once: no step ever comes to notice, the next request brings a ticket
    {
        Stages stage(*model, 2, 2);
        std::vector<StagePayload> encoded = stage.encode({pcm[4], pcm[2]});
        const RequestId running = stage.add(std::move(encoded[0]));
        CHECK(stage.step() && stage.step());
        stage.cancel(running);
        CHECK(!stage.step() && !stage.open());
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(stage.open() && !stage.open());
        const RequestId next = stage.add(pcm[1]);
        while (stage.step()) {}
        CHECK(stage.text[next] == alone[1] && stage.open());
    }

    // a decoder that only stood still for as long: nobody loses a slot, the ticket waits its turn
    {
        Stages stage(*model, 2, 3);
        std::vector<RequestId> ids;
        for (StagePayload & p : stage.encode({pcm[4], pcm[2]})) ids.push_back(stage.add(std::move(p)));
        CHECK(stage.step() && !stage.open());
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(stage.open());
        std::vector<StagePayload> third = stage.encode({pcm[1]});
        CHECK(!third[0].features.empty());
        while (stage.done.empty()) CHECK(stage.step()); // the stage holds two requests
        ids.push_back(stage.add(std::move(third[0])));
        while (stage.step()) {}
        CHECK(stage.text[ids[0]] == alone[4] && stage.text[ids[1]] == alone[2] && stage.text[ids[2]] == alone[1]);
    }

    // The lease comes before the message that closes the input: the request waits for it, and
    // ends once. One without frames ends without text.
    {
        Stages stage(*model, 2, 2);
        const RequestId id = stage.add(std::move(stage.encode({pcm[0]})[0]), /*close=*/ false);
        CHECK(stage.step() && stage.prefills == 1);
        CHECK(!stage.step() && stage.n_active() == 1);
        stage.close(id);
        const RequestId none = stage.add(std::vector<float>(100));
        while (stage.step()) {}
        CHECK(stage.text[id] == alone[0] && stage.text[none].empty() && stage.done.size() == 2);
    }

    // The same model from GGUF. Its length limit is the published model's, so a transcript that
    // ended at the tiny one goes on; the Q8_0 weights are other numbers, but as good in a batch as alone.
    write_tiny_gguf(dir / "tiny", dir / "f32", GGML_TYPE_F32);
    write_tiny_gguf(dir / "tiny", dir / "q8_0", GGML_TYPE_Q8_0);
    for (const char * type : {"f32", "q8_0"}) {
        const auto gguf = load_model((dir / type / "tiny.gguf").string(), cpu);
        CHECK(std::string(gguf->arch()) == "cohere-transcribe-2" && gguf->describe().find("2 languages") != std::string::npos);
        PipelineRunner runner(*gguf);
        runner.start();
        Client client(runner);
        std::vector<std::string> ids, one;
        for (size_t i = 0; i < 6; ++i) one.push_back(transcript(client, submit(client, pcm[i])));
        for (size_t i = 0; i < 6; ++i) ids.push_back(submit(client, pcm[i]));
        for (size_t i = 0; i < 6; ++i) {
            const std::string got = transcript(client, ids[i]);
            if (std::strcmp(type, "f32") == 0) CHECK(got == one[i] && got.compare(0, alone[i].size(), alone[i]) == 0);
        }
    }
    fs::rename(dir / "q8_0" / "mmproj-tiny.gguf", dir / "q8_0" / "elsewhere.gguf");
    CHECK(throws([&] { load_model((dir / "q8_0" / "tiny.gguf").string(), cpu); }, "its encoder, mmproj-tiny.gguf, is not next to it"));

    // a variant the code does not implement
    write_tiny(dir / "gelu", "gelu");
    CHECK(throws([&] { load_model((dir / "gelu").string(), cpu); }, "hidden_act = gelu, only silu is supported"));
}

//
// the real checkpoint
//

#ifdef VWEDJAT_TEST_HAS_WAV
static void test_real(const std::string & path, const std::string & device) {
    nlohmann::json samples;
    std::ifstream(path + "/tests/samples.json") >> samples;
    auto ml = ModelLoader::open(path);
    ggml_backend_dev_t dev = find_device(device);
    std::vector<std::vector<float>> pcm;
    Texts want, langs, names;
    for (const auto & s : samples.at("samples")) {
        std::ifstream file(path + "/tests/" + s.at("audio").get<std::string>(), std::ios::binary);
        CHECK(file);
        std::stringstream bytes;
        bytes << file.rdbuf();
        const Audio audio = decode_wav(bytes.str());
        CHECK(audio.sample_rate == 16000);
        pcm.push_back(audio.samples);
        want.push_back(s.at("outputs").at("verbatim").at("transcript"));
        langs.push_back(s.at("language"));
        names.push_back(s.at("sample_id"));
    }
    CHECK(!pcm.empty());

    int wrong = 0;
    const auto compare = [&](const char * how, size_t i, const std::string & got, const std::string & expected) {
        if (got == expected) return;
        ++wrong;
        std::printf("%s, %s:\n  got      %s\n  expected %s\n", how, names[i].c_str(), got.c_str(), expected.c_str());
    };
    { // with the language of each clip, as the reference ran them: alone, then in batches
        ct::Shared s;
        std::unique_ptr<Weights> weights;
        ct::load(*ml, dev, s, weights);
        GraphRunner graphs(dev);
        ct::CohereDecoderKVCachePool kv(s.p, dev, 8);
        const ct::EncodedFrames to(s.p, dev, 8);
        ct::Encoder encoder(s);
        ct::Decoder decoder(s, graphs, kv);
        for (const size_t batch : {size_t(1), size_t(8)}) {
            for (size_t first = 0; first < pcm.size(); first += batch) {
                const size_t n = std::min(batch, pcm.size() - first);
                std::vector<const std::vector<float> *> in;
                std::vector<int> slots;
                std::vector<std::vector<int32_t>> tokens;
                for (size_t k = 0; k < n; ++k) {
                    in.push_back(&pcm[first + k]);
                    slots.push_back(int(k));
                    tokens.push_back(ct::prompt(s, langs[first + k]));
                }
                encoder.wait(encoder.submit(in, slots, to));
                std::vector<ct::Decoder::Source> sources;
                for (size_t k = 0; k < n; ++k) sources.push_back({int(k), ct::Params::encoder_frames(s.p.mel_frames(int64_t(in[k]->size())))});
                decoder.begin(sources, to);
                Texts text(n);
                std::vector<ct::Detokenizer> detok(n);
                while (!slots.empty()) {
                    const std::vector<int32_t> best = decoder.forward(slots, tokens);
                    std::vector<int> going;
                    std::vector<std::vector<int32_t>> next;
                    for (size_t j = 0; j < slots.size(); ++j) {
                        const int32_t t = best[j];
                        const int slot = slots[j];
                        if (t == int32_t(s.p.eos_id) || decoder.n_past(slot) + 1 >= int(s.p.max_length)) continue;
                        text[size_t(slot)] += detok[size_t(slot)].add(s, t);
                        going.push_back(slot);
                        next.push_back({t});
                    }
                    slots  = std::move(going);
                    tokens = std::move(next);
                }
                for (size_t k = 0; k < n; ++k) compare(batch == 1 ? "alone" : "batch of 8", first + k, text[k] + detok[k].finish(), want[first + k]);
            }
        }
        std::printf("cohere: %zu clips against Transformers, alone and in batches of 8: %d differ\n", pcm.size(), wrong);
    }
    { // the pipeline, where the model detects the language: all at once against one at a time
        LoadOptions opts;
        opts.device = device;
        const auto model = load_model(path, opts);
        TaskEngineArgs args;
        args.asr.max_slots      = 6;
        args.asr.max_batch_size = 4;
        PipelineRunner runner(*model, args);
        runner.start();
        Client client(runner);
        Texts alone;
        for (const std::vector<float> & p : pcm) alone.push_back(transcript(client, submit(client, p)));
        std::vector<std::string> ids;
        for (const std::vector<float> & p : pcm) ids.push_back(submit(client, p));
        const int before = wrong;
        for (size_t i = 0; i < ids.size(); ++i) compare("pipeline, all at once", i, transcript(client, ids[i]), alone[i]);
        std::printf("cohere: %zu clips through 6 slots at once against one at a time: %d differ\n", ids.size(), wrong - before);
        const int before_named = wrong;
        ids.clear();
        for (size_t i = 0; i < pcm.size(); ++i) ids.push_back(submit(client, pcm[i], langs[i]));
        for (size_t i = 0; i < ids.size(); ++i) compare("pipeline, with the language", i, transcript(client, ids[i]), want[i]);
        std::printf("cohere: %zu clips through the pipeline with their language, against Transformers: %d differ\n", ids.size(), wrong - before_named);
    }
    std::fflush(stdout); // CHECK leaves without it
    CHECK(wrong == 0);
}
#endif

int main(int argc, char ** argv) {
    const fs::path dir = fs::path(argc > 1 ? argv[1] : ".") / "cohere";
    test_text();
    test_slots();
    test_tiny(dir);
    test_fbank(dir / "tiny");
    const char * path = std::getenv("VWEDJAT_TEST_COHERE");
    const char * name = std::getenv("VWEDJAT_TEST_DEVICE");
    const std::string device = name ? name : "";
    if (!path) {
        std::printf("real checkpoint skipped (set VWEDJAT_TEST_COHERE)\n");
    } else if (device.empty() && ggml_backend_dev_type(find_device("")) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        std::printf("real checkpoint skipped (no GPU; set VWEDJAT_TEST_DEVICE=CPU to run it there)\n");
    } else {
#ifdef VWEDJAT_TEST_HAS_WAV
        test_real(path, device);
#else
        std::printf("real checkpoint skipped (built without the server's WAV reader)\n");
#endif
    }
    std::printf("test_cohere: ok\n");
    return 0;
}
