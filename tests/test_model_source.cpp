// --model: local paths vs Hugging Face repos, which repo files --load-format and the
// repo:QUANT tag pick, and where they go in the Hugging Face cache.
// No network: the repo listings are written out here.

#include "serve/model_source.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

using namespace vwedjat::serve;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// the error message, or "" when no std::invalid_argument is thrown
static std::string error_of(const std::vector<HfFile> & files, const ModelSource & src) {
    try {
        plan_hf_download(files, src);
    } catch (const std::invalid_argument & e) {
        return e.what();
    }
    return "";
}

static bool contains(const std::string & s, const std::string & part) {
    return s.find(part) != std::string::npos;
}

int main() {
    // what is a repo id
    CHECK(is_hf_repo("nvidia/nemotron-3.5-asr-streaming-0.6b"));
    CHECK(is_hf_repo("unsloth/Qwen3-0.6B-GGUF:Q4_K_M")); // the GGUF file as a tag, as vLLM and llama.cpp
    CHECK(!is_hf_repo("unsloth/Qwen3-0.6B-GGUF:Q4-K-M"));
    CHECK(!is_hf_repo("C:/models/x.gguf"));
    CHECK((split_quant_tag("unsloth/Qwen3-0.6B-GGUF:Q4_K_M") == std::pair<std::string, std::string>{"unsloth/Qwen3-0.6B-GGUF", "Q4_K_M"}));
    CHECK((split_quant_tag("u/m") == std::pair<std::string, std::string>{"u/m", ""}));
    CHECK(!is_hf_repo("models/x.gguf"));                                // a weights file, even when missing
    CHECK(!is_hf_repo("/abs/path.gguf"));
    CHECK(!is_hf_repo("model.gguf"));
    CHECK(!is_hf_repo("a/b/c"));
    CHECK(!is_hf_repo("."));

    // NVIDIA's Nemotron repo (abridged): one GGUF, safetensors, a .nemo, docs and images
    const std::string nv = "nvidia/nemotron-3.5-asr-streaming-0.6b";
    const std::vector<HfFile> nemotron = {
        {".gitattributes", 1}, {"README.md", 1}, {"config.json", 2}, {"generation_config.json", 1},
        {"model.safetensors", 2552}, {"nemotron-3.5-asr-streaming-0.6b.nemo", 2368},
        {"nemotron-3.5-asr-streaming-0.6b.q8_0.gguf", 742}, {"processor_config.json", 1},
        {"tokenizer.json", 1}, {"tokenizer_config.json", 1}, {"arch_slide10.png", 1},
    };
    // both formats: --load-format is needed ("auto" is the same as none)
    CHECK(contains(error_of(nemotron, {nv, ""}), "--load-format gguf or --load-format safetensors"));
    CHECK(contains(error_of(nemotron, {nv, "auto"}), "--load-format gguf or --load-format safetensors"));
    // the only GGUF file needs no tag; a tag alone means GGUF
    HfPlan p = plan_hf_download(nemotron, {nv, "gguf"});
    CHECK(p.files.size() == 1 && p.load == "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf");
    CHECK(plan_hf_download(nemotron, {nv + ":Q8_0", ""}).load == p.load);
    CHECK(plan_hf_download(nemotron, {nv + ":Q8_0", "GGUF"}).load == p.load);
    // a quant it does not have: the error lists the ones it has
    const std::string missing = error_of(nemotron, {nv + ":q4_k_m", ""});
    CHECK(contains(missing, "no GGUF file for :q4_k_m") && contains(missing, "q8_0"));
    // safetensors: weights, configs, tokenizer; not the .nemo, the GGUF, docs or images
    p = plan_hf_download(nemotron, {nv, "safetensors"});
    CHECK(p.load.empty() && p.files.size() == 5);
    CHECK(contains(error_of(nemotron, {nv + ":q8_0", "safetensors"}), "tag picks a GGUF file"));
    CHECK(contains(error_of(nemotron, {nv, "onnx"}), "--load-format is auto, gguf or safetensors"));

    // a safetensors-only repo needs neither flag
    const std::vector<HfFile> zipformer = {
        {"README.md", 1}, {"bpe.model", 1}, {"config.json", 1}, {"model.safetensors", 262}, {".gitattributes", 1},
    };
    p = plan_hf_download(zipformer, {"dotieuthien/zipformer-en", ""});
    CHECK(p.load.empty() && p.files.size() == 3);
    CHECK(contains(error_of(zipformer, {"dotieuthien/zipformer-en", "gguf"}), "no GGUF"));
    CHECK(contains(error_of(zipformer, {"dotieuthien/zipformer-en:Q8_0", ""}), "no GGUF file for the :Q8_0 tag"));

    // several GGUF files: a tag is needed, matched as a whole token (f16 is not bf16);
    // imatrix and mmproj files are not models
    const std::vector<HfFile> many = {
        {"Model-BF16.gguf", 10}, {"Model-F16.gguf", 10}, {"Model-Q4_K_M.gguf", 4}, {"Model-Q8_0.gguf", 8},
        {"imatrix_unsloth.gguf", 1}, {"mmproj-F16.gguf", 1},
    };
    const std::string none = error_of(many, {"u/m", ""});
    CHECK(contains(none, "u/m:QUANT") && contains(none, "q4_k_m") && !contains(none, "imatrix"));
    CHECK(plan_hf_download(many, {"u/m:f16", ""}).load == "Model-F16.gguf");
    CHECK(plan_hf_download(many, {"u/m:bf16", ""}).load == "Model-BF16.gguf");
    CHECK(plan_hf_download(many, {"u/m:Q4_K_M", ""}).load == "Model-Q4_K_M.gguf");
    CHECK(plan_hf_download(many, {"u/m:Q8_0", ""}).files.size() == 1);
    CHECK(contains(error_of(many, {"u/m:q4_k", ""}), "no GGUF file for :q4_k")); // not a prefix of q4_k_m

    // Cohere stores the encoder next to the decoder. Match the directory and the
    // full name, even when another quant or a different directory comes first.
    const std::string cohere = "ggml-org/cohere-transcribe-2.0-GGUF";
    const std::string q8 = "cohere-transcribe-2.0-Q8_0.gguf";
    const std::vector<HfFile> pair = {
        {"mmproj-" + q8, 20}, {"sub/mmproj-cohere-transcribe-2.0-BF16.gguf", 30},
        {"sub/cohere-transcribe-2.0-BF16.gguf", 3}, {"sub/mmproj-" + q8, 21}, {"sub/" + q8, 2},
    };
    CHECK(contains(error_of(pair, {cohere, ""}), ":QUANT"));
    p = plan_hf_download(pair, {cohere + ":q8_0", ""});
    CHECK(p.load == "sub/" + q8 && p.files.size() == 2);
    CHECK(p.files[0].path == p.load && p.files[1].path == "sub/mmproj-" + q8 && p.files[1].size == 21);
    p = plan_hf_download({{"mmproj-" + q8, 20}, {q8, 2}}, {cohere, "gguf"});
    CHECK(p.load == q8 && p.files.size() == 2 && p.files[1].path == "mmproj-" + q8);

    // one quant in two files: refused, never the first one
    const std::vector<HfFile> twice = {{"a/M-Q8_0.gguf", 8}, {"b/M-Q8_0.gguf", 8}};
    CHECK(contains(error_of(twice, {"u/m:q8_0", ""}), "matches several files"));

    // split GGUF files are refused
    const std::vector<HfFile> split = {{"M-Q8_0-00001-of-00002.gguf", 5}, {"M-Q8_0-00002-of-00002.gguf", 5}};
    CHECK(contains(error_of(split, {"u/m:q8_0", ""}), "split"));

    // the cache of huggingface_hub, and a repo's folder in it
    auto set_env = [](const char * name, const char * value) {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value) setenv(name, value, 1);
        else unsetenv(name);
#endif
    };
    set_env("HF_HUB_CACHE", "/data/hub");
    set_env("HF_HOME", "/data/hf");
    CHECK(default_download_dir() == "/data/hub");
    set_env("HF_HUB_CACHE", nullptr);
    CHECK(default_download_dir() == (std::filesystem::path("/data/hf") / "hub").string());
    set_env("HF_HOME", nullptr);
    set_env("XDG_CACHE_HOME", "/data/xdg");
    CHECK(default_download_dir() == (std::filesystem::path("/data/xdg") / "huggingface" / "hub").string());
    set_env("XDG_CACHE_HOME", nullptr);
    CHECK(contains(default_download_dir(), (std::filesystem::path(".cache") / "huggingface" / "hub").string()));
    CHECK(hf_repo_dir("/c", "dotieuthien/zipformer-en") ==
          (std::filesystem::path("/c") / "models--dotieuthien--zipformer-en").string());

    // --load-format on a local path is refused, not ignored
    bool refused = false;
    try {
        resolve_model_path({"models/x.gguf", "safetensors"});
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    CHECK(refused && resolve_model_path({"models/x.gguf", ""}) == "models/x.gguf");

    std::printf("test_model_source: ok\n");
    return 0;
}
