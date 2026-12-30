#pragma once

#include <vwedjat/client.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>

#include "serve/admission.hpp"
#include "serve/transcription/transcription_chunking.hpp"

#include <memory>
#include <string>
#include <vector>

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

// The model named in the request (by its served name or its architecture) when it
// declares this capability, otherwise the first one that does, so clients sending
// "whisper-1" or "tts-1" still work. Null: none does.
ServedModel * pick_model(std::vector<ServedModel> & models, bool ModelCapabilities::*capability, const std::string & name);

} // namespace vwedjat::serve
