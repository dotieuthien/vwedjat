#pragma once

// HTTP routes (sglang_omni/serve/openai_api.py): create_app() registers them on a server.
//
//   GET  /health
//   GET  /v1/models
//   GET  /model_info
//   POST /v1/audio/transcriptions
//   POST /v1/audio/speech

#include <vwedjat/client.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>

#include <memory>
#include <vector>

namespace httplib {
class Server;
}

namespace vwedjat::serve {

// One served model: its pipeline and the client the routes call.
struct ServedModel {
    std::unique_ptr<Model>          model;
    std::unique_ptr<PipelineRunner> runner;
    std::unique_ptr<Client>         client;
};

void create_app(httplib::Server & app, std::vector<ServedModel> & models);

} // namespace vwedjat::serve
