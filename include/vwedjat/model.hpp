#pragma once

#include <vwedjat/pipeline.hpp>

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

// Every model implements this. Implementations live in src/models/<name>/:
//   <name>.cpp  hparams, pipeline layout, one StageRunner per stage, load_<name>()
//   <name>.hpp  Params and the model's networks
//   one .cpp per network (encoder.cpp, llm.cpp, ...)
class Model {
public:
    virtual ~Model() = default;

    virtual const char * arch() const = 0; // "nemotron-asr", "cosyvoice3"
    virtual Task         task() const = 0;
    virtual uint32_t     sample_rate() const = 0;
    virtual std::string  describe() const = 0;

    // stages, their schedulers and how they connect
    virtual PipelineSpec pipeline() const = 0;

    // model code for one stage of pipeline()
    virtual std::unique_ptr<StageRunner> create_runner(const std::string & stage) const = 0;

    // TODO: load_weights(device)
};

// .gguf file, .safetensors file or HF folder; throws std::runtime_error
std::unique_ptr<Model> load_model(const std::string & path);

// pipeline() with a runner from create_runner() for each stage
std::unique_ptr<Pipeline> make_pipeline(const Model & model);

} // namespace vwedjat
