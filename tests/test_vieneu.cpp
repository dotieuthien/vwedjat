// VieNeu-TTS v3 Turbo:
//   - the GGUF keys and the original config files describe the same model: a GGUF with the
//     keys of the converter, and a folder of the original config.json, tokenizer.json and
//     speech_tokenizer/config.json, load to the same hparams and pipeline;
//   - another architecture is not this model;
//   - sea-g2p, when the build downloaded it (-DVWEDJAT_SEA_G2P=ON), phonemizes Vietnamese;
//   - with VWEDJAT_TEST_VIENEU=<GGUF, or the folder of the original files>, every tensor of
//     the real checkpoint is declared and loads (on VWEDJAT_TEST_DEVICE, default CPU).

#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>

#include "models/vieneu_3_turbo_tts_streaming/vieneu_3_turbo_tts_streaming.hpp"

#include <ggml.h>
#include <gguf.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vwedjat;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// The model, at the sizes of pnnbao-ump/VieNeu-TTS-v3-Turbo (update/) and
// OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano.
struct CodecStageSize { int in, out, layers; double context; int patch; };
const CodecStageSize kStages[] = {{192, 768, 4, 10, 2}, {384, 768, 2, 8, 2}, {384, 768, 2, 6, 2}, {384, 240, 4, 4, 240}};

void write_file(const fs::path & path, const std::string & text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path) << text;
}

std::string write_gguf(const fs::path & dir, const char * arch) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch);
    auto u32 = [&](const std::string & k, uint32_t v) { gguf_set_val_u32(g, k.c_str(), v); };
    auto f32 = [&](const std::string & k, float v) { gguf_set_val_f32(g, k.c_str(), v); };
    u32("vieneu3.block_count", 12);
    u32("vieneu3.embedding_length", 768);
    u32("vieneu3.attention.head_count", 12);
    u32("vieneu3.attention.head_count_kv", 4);
    u32("vieneu3.attention.key_length", 64);
    u32("vieneu3.feed_forward_length", 3072);
    f32("vieneu3.rope.freq_base", 10000.0f);
    f32("vieneu3.attention.layer_norm_rms_epsilon", 1e-6f);
    u32("vieneu3.acoustic.block_count", 1);
    u32("vieneu3.acoustic.attention.head_count", 8);
    u32("vieneu3.acoustic.feed_forward_length", 2048);
    u32("vieneu3.vocab_size", 419);
    u32("vieneu3.audio_vocab_size", 1024);
    u32("vieneu3.codebook_count", 16);
    u32("vieneu3.speaker_embedding_length", 192);
    u32("vieneu3.token.text_prompt_start", 3);
    u32("vieneu3.token.text_prompt_end", 4);
    u32("vieneu3.token.speech_start", 5);
    u32("vieneu3.token.speech_end", 6);
    u32("vieneu3.token.audio_pad", 1024);
    const char * styles[] = {"doc_truyen:18", "tin_tuc:17", "tu_nhien:16"};
    gguf_set_arr_str(g, "vieneu3.styles", styles, 3);
    u32("vieneu3.codec.sample_rate", 48000);
    u32("vieneu3.codec.frame_length", 3840);
    u32("vieneu3.codec.channel_count", 2);
    u32("vieneu3.codec.code_dim", 768);
    gguf_set_val_str(g, "vieneu3.codec.quantizer", "rlfq");
    u32("vieneu3.codec.rvq_dim", 512);
    u32("vieneu3.codec.codebook_dim", 8);
    u32("vieneu3.codec.codebook_size", 1024);
    u32("vieneu3.codec.patch", 4);
    u32("vieneu3.codec.stage_count", 4);
    for (size_t s = 0; s < 4; ++s) {
        const std::string n = "vieneu3.codec.stage." + std::to_string(s) + ".";
        u32(n + "input_length", uint32_t(kStages[s].in));
        u32(n + "output_length", uint32_t(kStages[s].out));
        u32(n + "block_count", uint32_t(kStages[s].layers));
        f32(n + "context_seconds", float(kStages[s].context));
        u32(n + "patch", uint32_t(kStages[s].patch));
        u32(n + "embedding_length", 256);
        u32(n + "feed_forward_length", 1024);
        u32(n + "attention.head_count", 4);
    }
    const char * tokens[] = {"<|pad|>", "a", "b", "ab"};
    const char * merges[] = {"a b"};
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tokens, 4);
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);

    const std::string path = (dir / (std::string("vieneu-") + arch + ".gguf")).string();
    CHECK(gguf_write_to_file(g, path.c_str(), /*only_meta =*/ true));
    gguf_free(g);
    return path;
}

// The original files, without weights: a safetensors file with no tensor.
std::string write_folder(const fs::path & dir) {
    const fs::path d = dir / "vieneu-safetensors";
    write_file(d / "config.json", R"({
      "model_type": "vieneu_v3", "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
      "num_key_value_heads": 4, "head_dim": 64, "intermediate_size": 3072, "rope_theta": 10000.0,
      "rms_norm_eps": 1e-06, "local_num_hidden_layers": 1, "local_num_attention_heads": 8,
      "local_intermediate_size": 2048, "text_vocab_size": 419, "audio_vocab_size": 1024, "n_vq": 16,
      "speaker_embedding_dim": 192, "text_prompt_start_token_id": 3, "text_prompt_end_token_id": 4,
      "speech_generation_start_token_id": 5, "speech_generation_end_token_id": 6, "audio_pad_token_id": 1024,
      "style_labels": {"doc_truyen": 18, "tin_tuc": 17, "tu_nhien": 16}})");
    write_file(d / "tokenizer.json",
               R"({"model": {"type": "BPE", "vocab": {"<|pad|>": 0, "a": 1, "b": 2, "ab": 3}, "merges": [["a", "b"]]}})");
    std::string dec = R"([{"module_type": "PatchedPretransform", "patch_size": 4})";
    for (const CodecStageSize & s : kStages) {
        dec += R"(, {"module_type": "Transformer", "causal": true, "norm": "layer_norm", "gating": "none",
                     "positional_embedding": "rope", "d_model": 256, "dim_feedforward": 1024, "num_heads": 4,
                     "input_dimension": )" + std::to_string(s.in) + R"(, "output_dimension": )" + std::to_string(s.out) +
               R"(, "num_layers": )" + std::to_string(s.layers) + R"(, "context_duration": )" + std::to_string(s.context) +
               R"(}, {"module_type": "PatchedPretransform", "patch_size": )" + std::to_string(s.patch) + "}";
    }
    write_file(d / "speech_tokenizer" / "config.json", R"({"model_type": "moss-audio-tokenizer", "sample_rate": 48000,
      "downsample_rate": 3840, "number_channels": 2, "code_dim": 768,
      "quantizer_kwargs": {"quantizer_type": "rlfq", "num_quantizers": 16, "rvq_dim": 512, "codebook_dim": 8,
                           "codebook_size": 1024},
      "decoder_kwargs": )" + dec + "]}");
    std::ofstream st(d / "model.safetensors", std::ios::binary);
    const uint64_t n = 2;
    st.write(reinterpret_cast<const char *>(&n), sizeof n);
    st << "{}";
    return d.string();
}

void check_model(const Model & m) {
    CHECK(std::string(m.arch()) == "vieneu-3-turbo-tts-streaming");
    CHECK(m.task() == Task::TTS);
    CHECK(m.sample_rate() == 48000);
    const std::string d = m.describe();
    CHECK(d.find("backbone 12 layers, d_model 768") != std::string::npos);
    CHECK(d.find("16 codebooks of 1024 per 80 ms frame") != std::string::npos);
    CHECK(d.find("codec 4 stages, 12 layers, 48 kHz") != std::string::npos);
    const PipelineConfig config = m.pipeline_config();
    CHECK(config.stages.size() == 3);
    CHECK(config.stages[0].name == "preprocessing" && config.stages[0].scheduler == SchedulerKind::Simple);
    CHECK(config.stages[1].name == "tts_engine" && config.stages[1].scheduler == SchedulerKind::Omni);
    CHECK(config.stages[2].name == "vocoder" && config.stages[2].scheduler == SchedulerKind::StreamingVocoder);
    CHECK(config.stages[2].params.first_chunk == 2 * 16 && config.stages[2].params.chunk == 4 * 16);
}

void test_formats(const fs::path & dir) {
    LoadOptions header_only;
    header_only.weights = false;
    const auto gguf = load_model(write_gguf(dir, "vieneu3"), header_only);
    const auto st   = load_model(write_folder(dir), header_only);
    check_model(*gguf);
    check_model(*st);
    CHECK(gguf->describe() == st->describe());
    PipelineRunner runner(*gguf); // every stage gets a model runner
    std::printf("vieneu: %s\n", gguf->describe().c_str());

    bool refused = false;
    try {
        load_model(write_gguf(dir, "llama"), header_only);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    CHECK(refused);
}

void test_g2p() {
#ifdef VWEDJAT_HAS_SEA_G2P
    const vieneu_3_turbo_tts_streaming::SeaG2p g2p;
    const std::string ph   = g2p.phonemize("Xin chào Việt Nam.");
    const std::string norm = g2p.normalize("Giá 3,5 triệu đồng.");
    std::printf("sea-g2p: \"Xin chào Việt Nam.\" -> \"%s\"; \"Giá 3,5 triệu đồng.\" -> \"%s\"\n", ph.c_str(), norm.c_str());
    CHECK(!ph.empty() && ph != "Xin chào Việt Nam.");
    CHECK(norm.find("ba") != std::string::npos && norm.find("3,5") == std::string::npos); // the number spelled out
#else
    std::printf("sea-g2p: skipped (configure with -DVWEDJAT_SEA_G2P=ON)\n");
#endif
}

void test_checkpoint() {
    const char * path = std::getenv("VWEDJAT_TEST_VIENEU");
    if (!path) {
        std::printf("checkpoint: skipped (set VWEDJAT_TEST_VIENEU)\n");
        return;
    }
    LoadOptions opts;
    const char * dev = std::getenv("VWEDJAT_TEST_DEVICE");
    opts.device = dev ? dev : "CPU";
    const auto m = load_model(path, opts); // throws on a missing, mis-shaped or unused tensor
    std::printf("checkpoint: %s\n", m->describe().c_str());
    check_model(*m);
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";
    test_formats(dir);
    test_g2p();
    test_checkpoint();
    std::printf("test_vieneu: ok\n");
    return 0;
}
