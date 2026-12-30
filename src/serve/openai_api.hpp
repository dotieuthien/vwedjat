#pragma once

// HTTP routes (sglang_omni/serve/openai_api.py): create_app() registers them on a server.
//
//   GET  /health
//   GET  /v1/models
//   GET  /model_info
//   POST /v1/audio/transcriptions
//   POST /v1/audio/speech
//   GET, POST /v1/audio/voices, DELETE /v1/audio/voices/{id}
//   GET  /metrics                    (with enable_metrics)
//   GET  /openapi.json, GET /docs    OpenAPI description, Swagger UI

#include <vwedjat/client.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>

#include "serve/admission.hpp"
#include "serve/transcription_chunking.hpp"
#include "serve/voice_store.hpp"

#include <memory>
#include <vector>

namespace httplib {
class Server;
}

namespace vwedjat::serve {

// One served model: its pipeline and the client the routes call.
struct ServedModel {
    std::string                     name;  // --served-model-name: the id in the API
    std::unique_ptr<Model>          model;
    std::unique_ptr<PipelineRunner> runner;
    std::unique_ptr<Client>         client;
    AudioChunking                   chunking; // long uploads to /v1/audio/transcriptions (the model's)
    std::shared_ptr<Admission>      admission; // --max-running-requests, --max-queued-requests; null = no limit
};

// The routes, and GET / a page to try the models from a browser. `voices` holds the uploaded
// voices and outlives the server; null: uploads are refused.
void create_app(httplib::Server & app, std::vector<ServedModel> & models, bool enable_metrics = false,
                VoiceStore * voices = nullptr);

} // namespace vwedjat::serve
