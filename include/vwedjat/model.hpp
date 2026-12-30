#pragma once

#include <vwedjat/config.hpp>
#include <vwedjat/model_runner.hpp>
#include <vwedjat/scheduler.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

//
// devices
//

struct Device {
    std::string name;
    std::string description;
    std::string type; // cpu, gpu, igpu, accel
};

void init_backends(); // load every ggml backend built into this binary
std::vector<Device> list_devices();

//
// models
//

enum class Task { ASR, TTS };

const char * to_string(Task task);

// What a model serves, declared by the model: the server sends each endpoint only to a
// model that declares it.
struct ModelCapabilities {
    bool transcription = false; // a whole recording -> text (/v1/audio/transcriptions)
    bool realtime      = false; // audio as it comes -> text as it is decoded (/v1/realtime)
    bool speech        = false; // text -> audio (/v1/audio/speech)
};

// the names of those it declares, in this order: {"transcription", "realtime"}
std::vector<std::string> to_strings(const ModelCapabilities & capabilities);

// Every model implements this. Implementations live in src/models/<name>/:
//   <name>.cpp  hparams, pipeline_config(), one ModelRunner per stage, load_<name>()
//   <name>.hpp  Params and the model's networks
//   one .cpp per network (encoder.cpp, llm.cpp, ...)
class Model {
public:
    virtual ~Model() = default;

    virtual const char * arch() const = 0; // "nemotron-3.5-asr-streaming", "cosyvoice-3-tts-streaming"; the model id in the API
    virtual Task         task() const = 0;
    virtual uint32_t     sample_rate() const = 0;
    virtual std::string  describe() const = 0;
    virtual ModelCapabilities capabilities() const = 0;

    // Why the model does not take this value of a request parameter (a language or a voice
    // it does not have), or empty if it does. Asked before a request enters the pipeline: a
    // runner that refused it there would fail every request of its batch. A name the model
    // does not read is taken.
    virtual std::string check_param(const std::string & /*name*/, const std::string & /*value*/) const { return {}; }

    // stages, the core scheduler of each and how they connect
    virtual PipelineConfig pipeline_config() const = 0;

    // model code for one stage of pipeline_config()
    virtual std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const = 0;

    // The scheduler of one stage: the model's own subclass of the core scheduler
    // stage.scheduler names, named <Model><Stage><Core> (schedulers.hpp).
    virtual std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const = 0;
};

struct LoadOptions {
    std::string device;          // a name from list_devices() ("CPU", "Metal", "CUDA0"), case ignored;
                                 // empty = the first GPU, else the CPU
    bool        weights = true;  // false: hparams and pipeline only, no tensor data (`vwedjat inspect`).
                                 // The model's runners then fail every batch.
};

// .gguf file, .safetensors file or HF folder. With opts.weights the model's weights
// are on the device when this returns. Throws std::runtime_error.
std::unique_ptr<Model> load_model(const std::string & path, const LoadOptions & opts = {});

} // namespace vwedjat
