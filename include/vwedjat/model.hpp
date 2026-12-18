#pragma once

#include <vwedjat/batch_policy.hpp>
#include <vwedjat/config.hpp>
#include <vwedjat/model_runner.hpp>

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

enum class Task {
    ASR, // speech in, text out
    TTS, // text in, speech out
    S2S, // speech in, speech and text out, full duplex
};

const char * to_string(Task task);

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

    // stages, their default batch policies and how they connect
    virtual PipelineConfig pipeline_config() const = 0;

    // model code for one stage of pipeline_config()
    virtual std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const = 0;

    // how one stage forms its batches; nullptr = the default policy of stage.scheduler
    virtual std::unique_ptr<BatchPolicy> create_batch_policy(const StageConfig & /*stage*/) const { return nullptr; }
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
