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

#include "serve/served_model.hpp"
#include "serve/speech/speaker_sample_store.hpp"

#include <memory>
#include <vector>

namespace httplib {
class Server;
}

namespace vwedjat::serve {

// The routes, and GET / a page to try the models from a browser. `voices` holds the uploaded
// voices; null: uploads are refused.
void create_app(httplib::Server & app, std::vector<ServedModel> & models, bool enable_metrics = false,
                std::unique_ptr<SpeakerSampleStore> voices = nullptr);

} // namespace vwedjat::serve
