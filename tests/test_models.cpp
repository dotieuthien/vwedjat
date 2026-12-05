// Writes tiny checkpoints in both formats and checks that each loads into the right model.

#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>

#include <gguf.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

using namespace vwedjat;
namespace fs = std::filesystem;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

// HF-style folder: config.json + model.safetensors holding one F32 tensor of 4 values
static std::string write_safetensors_dir(const fs::path & dir, const std::string & config) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << config;

    const std::string header = R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})";
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
    out << header << std::string(16, '\0');
    return dir.string();
}

static std::string write_nemotron_gguf(const fs::path & dir) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str (g, "general.architecture", "asr");
    gguf_set_val_str (g, "asr.head_type", "rnnt");
    gguf_set_val_u32 (g, "asr.preprocessor.sample_rate", 16000);
    gguf_set_val_u32 (g, "asr.preprocessor.features", 128);
    gguf_set_val_u32 (g, "asr.encoder.n_layers", 24);
    gguf_set_val_u32 (g, "asr.encoder.d_model", 1024);
    gguf_set_val_u32 (g, "asr.encoder.subsampling_factor", 8);
    gguf_set_val_bool(g, "asr.encoder.cache_supported", true);
    gguf_set_val_u32 (g, "asr.encoder.train_right_ctx", 1);
    gguf_set_val_u32 (g, "asr.rnnt.vocab_size", 1024);
    const std::string path = (dir / "nemotron.gguf").string();
    CHECK(gguf_write_to_file(g, path.c_str(), true));
    gguf_free(g);
    return path;
}

static void check_nemotron(const Model & m) {
    CHECK(std::string(m.arch()) == "nemotron-asr");
    CHECK(m.task() == Task::ASR);
    CHECK(m.sample_rate() == 16000);
    const PipelineConfig config = m.pipeline_config();
    CHECK(config.stages.size() == 1);
    CHECK(config.stages[0].name == "asr" && config.stages[0].scheduler == SchedulerKind::Session);
    CHECK(config.stages[0].params.chunk == 16 * 160); // (1 + 1) * 8 mel frames of 160 samples
    PipelineRunner runner(m);                         // every stage gets a model runner
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";

    // the fake checkpoints have hparams but no tensors
    LoadOptions header_only;
    header_only.weights = false;

    // Nemotron, GGUF
    check_nemotron(*load_model(write_nemotron_gguf(dir), header_only));

    // Nemotron, safetensors + NeMo config
    check_nemotron(*load_model(write_safetensors_dir(dir / "nemotron_st", R"({
        "target": "nemo.collections.asr.models.EncDecRNNTBPEModel",
        "preprocessor": {"sample_rate": 16000, "features": 128},
        "encoder": {"n_layers": 24, "d_model": 1024, "subsampling_factor": 8,
                    "att_context_style": "chunked_limited", "att_context_size": [70, 1]},
        "decoder": {"vocab_size": 1024}
    })"), header_only));

    // CosyVoice3, safetensors
    auto tts = load_model(write_safetensors_dir(dir / "cosyvoice3_st", R"({
        "model_type": "cosyvoice3", "sample_rate": 24000, "token_rate": 25,
        "llm": {"n_layer": 24, "n_embd": 896, "speech_vocab_size": 6561}
    })"), header_only);
    CHECK(std::string(tts->arch()) == "cosyvoice3");
    CHECK(tts->task() == Task::TTS);
    CHECK(tts->sample_rate() == 24000);
    const PipelineConfig config = tts->pipeline_config();
    CHECK(config.stages.size() == 3);
    CHECK(config.stages[0].scheduler == SchedulerKind::Simple           && config.stages[0].next == "tts_engine");
    CHECK(config.stages[1].scheduler == SchedulerKind::Omni             && config.stages[1].next == "vocoder");
    CHECK(config.stages[2].scheduler == SchedulerKind::StreamingVocoder && config.stages[2].next.empty());
    PipelineRunner runner(*tts);

    // unknown format
    bool threw = false;
    try { load_model((dir / "model.bin").string(), header_only); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    return 0;
}
