#pragma once

#include <vwedjat/config.hpp>
#include <vwedjat/model_runner.hpp>
#include <vwedjat/scheduler.hpp>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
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

// Models declare supported operations explicitly. Two operations can share a route.
enum class Capability : uint32_t {
    Transcription         = 1u << 0, // file -> text
    RealtimeTranscription = 1u << 1, // live audio -> text
    Speech                = 1u << 2, // text -> audio
    RealtimeConversation  = 1u << 3, // full-duplex audio and text
};

class ModelCapabilities {
public:
    // not a default argument below: GCC 11 then refuses `return {Capability::Speech};`
    constexpr ModelCapabilities() = default;
    constexpr ModelCapabilities(std::initializer_list<Capability> capabilities) {
        for (Capability c : capabilities) flags_ |= static_cast<uint32_t>(c);
    }

    constexpr bool supports(Capability c) const { return (flags_ & static_cast<uint32_t>(c)) != 0; }

private:
    uint32_t flags_ = 0;
};

// the names of those it declares, in this order: {"transcription", "realtime", "speech", "conversation"}
std::vector<std::string> to_strings(const ModelCapabilities & capabilities);

// What a model that clones voices needs (the names of sglang-omni's pipeline configs, but the first).
struct VoiceCloning {
    bool speech_reference_required                   = false; // has no voice of its own: every request names a recording
    bool speech_reference_text_required              = false; // must know what the recording says
    bool speech_reference_text_excludes_instructions = false; // takes that text or Instructions, not both
};

// A parameter that only this model has: a field of the request, next to those of the API.
struct ModelParameter {
    std::string name; // "num_steps"
    ParamType   type;
};

// What a client may ask of a model that serves speech. The server refuses the rest before
// the request enters the pipeline, so a model lists only what its runners read.
struct SpeechSupport {
    // Values of SpeechParameter::Voice. The first is the default: a model with voices always
    // gets one of them, or a recording.
    std::vector<std::string> voices = {};
    // the others it takes, but Voice and Language, which have lists of their own
    std::vector<SpeechParameter> parameters = {};
    // Values of SpeechParameter::Language, BCP 47 ("vi", "en-US"). A client's "vi-VN" is
    // passed on as "vi" when only that is listed.
    std::vector<std::string> languages = {};
    // speaks with the voice of a recording: BatchItem::speaker
    std::optional<VoiceCloning> voice_cloning = std::nullopt;
    // Its own, beside `parameters`. The server checks their type. A name the API has already
    // (SpeechParameter, "input", ...) is refused when the model is loaded.
    std::vector<ModelParameter> model_parameters = {};
};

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

    // stages, the core scheduler of each and how they connect
    virtual PipelineConfig pipeline_config() const = 0;

    // model code for one stage of pipeline_config()
    virtual std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const = 0;

    // The scheduler of one stage: the model's own subclass of the core scheduler
    // stage.scheduler names, named <Model><Stage><Core> (schedulers.hpp).
    virtual std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const = 0;

    // for a model with the speech capability; by default one unnamed voice and no parameters
    virtual SpeechSupport speech_support() const { return {}; }

    // Refuses a request this model cannot serve, by throwing BadRequest: a value out of its
    // range, fields that do not go together, a recording that is too short. The Client calls it
    // for every request, on the caller's thread and from several at once, before the request
    // enters the pipeline, and the server also before the request waits for its place there: it
    // is for what reading the request tells, not for work. The input of a session
    // (Client::open_session) is still to come, so `inputs` can be empty. By default nothing is
    // refused.
    virtual void check_request(const OmniRequest & /*request*/) const {}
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
