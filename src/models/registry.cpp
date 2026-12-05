// Supported models. Each model is a folder, src/models/<name>/:
//   <name>.cpp  hparams, pipeline (stages + schedulers), stage runners, load_<name>()
//   <name>.hpp  Params and the model's networks, shared by the folder
//   one .cpp per network (encoder.cpp, llm.cpp, ...)
//
// To add one: create the folder, declare load_<name>() below, add it to kModels,
// and list the .cpp files in src/CMakeLists.txt.

#include <vwedjat/model.hpp>

#include "core/backend.hpp"
#include "core/model_loader.hpp"

#include <stdexcept>

namespace vwedjat {

// nullptr when the checkpoint is not this model. With a device, the model loads
// its weights onto it; with nullptr, hparams only.
std::unique_ptr<Model> load_nemotron_asr(const ModelLoader & file, ggml_backend_dev_t device);
std::unique_ptr<Model> load_cosyvoice3  (const ModelLoader & file, ggml_backend_dev_t device);

namespace {

using Loader = std::unique_ptr<Model> (*)(const ModelLoader &, ggml_backend_dev_t);

const Loader kModels[] = {
    load_nemotron_asr,
    load_cosyvoice3,
};

} // namespace

const char * to_string(Task task) {
    return task == Task::ASR ? "asr" : "tts";
}

std::unique_ptr<Model> load_model(const std::string & path, const LoadOptions & opts) {
    const auto file = ModelLoader::open(path);
    ggml_backend_dev_t device = opts.weights ? find_device(opts.device) : nullptr;
    for (Loader load : kModels) {
        if (auto model = load(*file, device)) {
            return model;
        }
    }
    throw std::runtime_error(std::string("no model matches this ") + to_string(file->format()) +
                             " checkpoint: " + path);
}

} // namespace vwedjat
