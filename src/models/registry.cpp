// Supported models. Each model is a folder, src/models/<name>/:
//   <name>.cpp  hparams, pipeline (stages + schedulers), stage runners, load_<name>()
//   <name>.hpp  Params and the model's networks, shared by the folder
//   one .cpp per network (encoder.cpp, llm.cpp, ...)
//
// To add one: create the folder, declare load_<name>() below, add it to kModels,
// and list the .cpp files in src/CMakeLists.txt.

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>

#include "core/backend.hpp"
#include "core/model_loader.hpp"

#include <chrono>
#include <stdexcept>

namespace vwedjat {

// nullptr when the checkpoint is not this model. With a device, the model loads
// its weights onto it; with nullptr, hparams only.
std::unique_ptr<Model> load_nemotron_3_5_asr_streaming(ModelLoader & ml, ggml_backend_dev_t device);
std::unique_ptr<Model> load_zipformer_asr_offline(ModelLoader & ml, ggml_backend_dev_t device);
std::unique_ptr<Model> load_cohere_transcribe_2(ModelLoader & ml, ggml_backend_dev_t device);
std::unique_ptr<Model> load_cosyvoice_3_tts_streaming(ModelLoader & ml, ggml_backend_dev_t device);
std::unique_ptr<Model> load_nemotronlabs_voicechat_s2s_streaming(ModelLoader & ml, ggml_backend_dev_t device);

namespace {

using Loader = std::unique_ptr<Model> (*)(ModelLoader &, ggml_backend_dev_t);

const Loader kModels[] = {
    load_nemotron_3_5_asr_streaming,
    load_zipformer_asr_offline,
    load_cohere_transcribe_2,
    load_cosyvoice_3_tts_streaming,
    load_nemotronlabs_voicechat_s2s_streaming,
};

} // namespace

const char * to_string(Task task) {
    switch (task) {
        case Task::ASR: return "asr";
        case Task::TTS: return "tts";
        case Task::S2S: return "s2s";
    }
    return "unknown";
}

std::vector<std::string> to_strings(const ModelCapabilities & capabilities) {
    std::vector<std::string> names;
    if (capabilities.supports(Capability::Transcription)) names.push_back("transcription");
    if (capabilities.supports(Capability::RealtimeTranscription)) names.push_back("realtime");
    if (capabilities.supports(Capability::Speech)) names.push_back("speech");
    if (capabilities.supports(Capability::RealtimeConversation)) names.push_back("conversation");
    return names;
}

std::unique_ptr<Model> load_model(const std::string & path, const LoadOptions & opts) {
    const auto start = std::chrono::steady_clock::now();
    const auto ml = ModelLoader::open(path);
    ggml_backend_dev_t device = opts.weights ? find_device(opts.device) : nullptr;
    for (Loader load : kModels) {
        if (auto model = load(*ml, device)) {
            if (device) {
                metrics::gauge("vwedjat_engine_load_weights_time", "Seconds to read the checkpoint and load its weights",
                               {{"model", model->arch()}})
                    .set(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            }
            return model;
        }
    }
    throw std::runtime_error(std::string("no model matches this ") + to_string(ml->format()) +
                             " checkpoint: " + path);
}

} // namespace vwedjat
