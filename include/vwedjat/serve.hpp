#pragma once

// OpenAI-compatible HTTP server (sglang_omni/serve/). `vwedjat serve` calls launch_server().

#include <vwedjat/pipeline.hpp>

#include <string>
#include <vector>

namespace vwedjat {

// One model to serve, as the command line gives it.
struct ServerModel {
    std::string model;             // a local path, or a Hugging Face repo "user/name" (GGUF: "user/name:QUANT")
    std::string load_format;       // repo files: "gguf" or "safetensors"; empty or "auto" when the repo has one kind
    std::string served_model_name; // the id in the API; empty = model
};

struct ServerArgs {
    std::vector<ServerModel> models;            // one pipeline per model
    std::string              revision = "main"; // of the Hugging Face repos
    std::string              download_dir;      // where repos are downloaded; empty = the Hugging Face cache
    std::string              host = "127.0.0.1";
    int                      port = 8080;
    std::string              device;            // where the weights go; empty = first GPU, else CPU
    // per model: requests in the pipeline at once, and how many more may wait for a
    // place; past both, HTTP 503
    int                      max_running_requests = 256;
    int                      max_queued_requests  = 256;
    TaskEngineArgs           engine;                // --asr.engine.*, --tts.engine.*: every stage of the models of a task
    std::string              voices_dir;            // where uploaded voices are kept; empty = uploads are refused
    bool                     enable_metrics = false; // GET /metrics, Prometheus text format
};

// Loads the models, starts their pipelines and serves until SIGINT / SIGTERM.
// Returns the process exit code.
int launch_server(const ServerArgs & args);

} // namespace vwedjat
