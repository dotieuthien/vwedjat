#pragma once

// OpenAI-compatible HTTP server (sglang_omni/serve/). `vwedjat serve` calls launch_server().

#include <string>
#include <vector>

namespace vwedjat {

struct ServerArgs {
    std::vector<std::string> model_paths;       // one pipeline per model
    std::string              host      = "127.0.0.1";
    int                      port      = 8080;
    int                      n_threads = 16;    // HTTP threads; each open request holds one
    std::string              device;            // where the weights go; empty = first GPU, else CPU
};

// Loads the models, starts their pipelines and serves until SIGINT / SIGTERM.
// Returns the process exit code.
int launch_server(const ServerArgs & args);

} // namespace vwedjat
