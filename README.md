# vwedjat

C++17 / [ggml](https://github.com/ggml-org/ggml) runtime for on-device voice models,
with an OpenAI-compatible server for ASR and TTS.

```sh
vwedjat serve -m nemotron-asr.gguf -m cosyvoice3.gguf --port 8080
curl localhost:8080/v1/audio/transcriptions -F file=@speech.wav
```

- **Runtime:** follows [sglang-omni](https://github.com/sgl-project/sglang-omni). A model is a
  pipeline of stages. Each stage runs its own scheduler loop on its own thread, and a
  Coordinator routes requests. The names follow sglang-omni: `Coordinator`, `Stage`,
  `ModelRunner`, `StagePayload`, `PipelineConfig`, `SimpleScheduler`, `OmniScheduler`, and so on.
- **Build:** follows [llama.cpp](https://github.com/ggml-org/llama.cpp). Devices are ggml
  options, with one CMake preset per device.
- **Checkpoints:** GGUF, or safetensors + `config.json`, through the same loading code.

## Status

The repo is a skeleton. The infrastructure works; model compute is still TODO.

| Part | State |
|---|---|
| Build, CMake presets, CI (Linux / macOS / Windows, CPU) | done |
| Checkpoint reading: GGUF and safetensors headers, hparams | done |
| Schedulers: `simple`, `session`, `omni`, `streaming_vocoder` | done, tested |
| Pipeline runtime: Coordinator, one thread per Stage, payloads, abort, errors | done, tested (also with ThreadSanitizer) |
| `Client` and OpenAI-compatible server (`vwedjat serve`) | done; model requests return 501 until the models run |
| Nemotron ASR, CosyVoice3: detection, pipeline config, model runners | done |
| Weight loading onto a ggml backend (name, shape and size checked) | done for Nemotron ASR (GGUF); CosyVoice3 waits for its format |
| Network compute (every `forward`, tokenizers) | **TODO** |

## Build

Requirements:
- CMake 3.21+
- a C++17 compiler
- Ninja (optional)
- the device's SDK when building for a GPU (CUDA, Vulkan, ROCm)

```sh
cmake --preset cpu-release          # configure; ggml, nlohmann_json and cpp-httplib are fetched on the first run
cmake --build --preset cpu-release  # build
ctest --preset cpu-release          # run the tests
```

To also load every weight of the real Nemotron checkpoint in the tests:

```sh
curl -L -o models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf \
  https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf
VWEDJAT_TEST_NEMOTRON=$PWD/models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf ctest --preset cpu-release
```

The output goes to `build/<preset>/`. Binaries are in `build/<preset>/bin/`.

### Presets

| Preset | Device | Notes |
|---|---|---|
| `cpu-debug` | CPU | for development: asserts, debugger |
| `cpu-release` | CPU | uses Accelerate (BLAS) on macOS |
| `metal-release` | Apple GPU | macOS only |
| `cuda-release` | NVIDIA | add `-DCMAKE_CUDA_ARCHITECTURES=86` (your GPU) |
| `vulkan-release` | Vulkan GPU | needs the Vulkan SDK |
| `hip-release` | AMD | needs ROCm |

You can add options on top of a preset, for example
`cmake --preset cuda-release -DCMAKE_CUDA_ARCHITECTURES=89`. Put personal presets in
`CMakeUserPresets.json`; it is git-ignored.

| Option | Default | |
|---|---|---|
| `VWEDJAT_BUILD_SERVER` | `ON` | `vwedjat serve`; pulls in cpp-httplib |
| `VWEDJAT_BUILD_TOOLS` | `ON` | the `vwedjat` command |
| `VWEDJAT_BUILD_TESTS` | `ON` | |
| `VWEDJAT_GGML_SOURCE_DIR` | | a local ggml checkout |
| `VWEDJAT_USE_SYSTEM_GGML` | `OFF` | an installed libggml |

ggml is looked up in this order:
1. an installed copy (`VWEDJAT_USE_SYSTEM_GGML`);
2. `VWEDJAT_GGML_SOURCE_DIR`;
3. `./ggml`;
4. fetched at `VWEDJAT_GGML_GIT_TAG` (default `v1.2.0`).

### Troubleshooting

- **Configure hangs at `Performing Test GGML_MACHINE_SUPPORTS_...`.** This is ggml
  probing CPU features. Add `-DGGML_NATIVE=OFF`.
- **Fetching fails behind a proxy, or you build offline.** Clone ggml once and pass
  `-DVWEDJAT_GGML_SOURCE_DIR`.

## Server

```sh
./build/cpu-release/bin/vwedjat serve -m nemotron-asr.gguf -m cosyvoice3.gguf --host 0.0.0.0 --port 8080
```

| Option | Default | |
|---|---|---|
| `--device NAME` | first GPU, else CPU | Where the weights go; names from `vwedjat devices`. |
| `-m, --model PATH` | (required) | `.gguf`, `.safetensors` or a model folder. Repeat it to serve several models; each gets its own pipeline. |
| `--host` | `127.0.0.1` | Use `0.0.0.0` to accept other machines. |
| `--port` | `8080` | |
| `--threads` | `16` | HTTP threads. Each open request holds one, so this caps concurrent requests. |

### Endpoints

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | | `{"status":"ok"}` |
| `GET /v1/models` | | Served models. The id is the arch: `nemotron-asr`, `cosyvoice3`. |
| `GET /model_info` | | Every model's task, sample rate and pipeline stages |
| `POST /v1/audio/transcriptions` | multipart: `file` (WAV, 16-bit or float, at the model's rate), `model`, `language`, `response_format` (`json` or `text`), `stream` | `{"text": ...}`. With `stream=true`: SSE `transcript.text.delta` events, then `transcript.text.done`. |
| `POST /v1/audio/speech` | JSON: `input`, `model`, `voice`, `response_format` (`wav` or `pcm`), `stream` | WAV or raw PCM. With `stream: true`: raw 16-bit PCM chunks while they are generated. |

A request goes to the model named in `model`. When no served model has that name, it
goes to the first model for the task, so `whisper-1` and `tts-1` also work. Errors use
the OpenAI format: 400 for bad input, 500 when the model fails, and 501 for model
code that is still TODO.

```sh
curl localhost:8080/v1/audio/transcriptions -F file=@speech.wav -F model=nemotron-asr
curl localhost:8080/v1/audio/transcriptions -F file=@speech.wav -F stream=true
curl localhost:8080/v1/audio/speech -H 'Content-Type: application/json' \
     -d '{"model":"cosyvoice3","input":"Xin chào","voice":"default"}' -o out.wav
```

You can also use the OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="none")

print(client.audio.transcriptions.create(model="nemotron-asr", file=open("speech.wav", "rb")).text)

with client.audio.speech.with_streaming_response.create(
        model="cosyvoice3", voice="default", input="Xin chào", response_format="wav") as r:
    r.stream_to_file("out.wav")
```

Not supported yet:
- resampling: the WAV must already be at the model's rate (16 kHz for Nemotron);
- mp3 and other codecs;
- `voice` prompts and `language`;
- the WebSocket APIs (`/v1/realtime`, `/v1/audio/speech/stream`).

## Other commands

```sh
vwedjat inspect model.gguf     # or model_dir/ with config.json + *.safetensors
vwedjat devices
```

Example output of `inspect`:

```
arch:        cosyvoice3
task:        tts
sample_rate: 24000
pipeline:
  preprocessing [simple] -> tts_engine
  tts_engine [omni] -> vocoder
  vocoder [streaming_vocoder]
```

## How it works

The runtime follows sglang-omni's roles. sglang-omni runs stages in separate processes
connected by ZMQ. vwedjat runs them in one process, one thread per stage, and a stage
hands its output straight to the next stage's inbox (sglang-omni's same-process path).

```
HTTP threads (serve/openai_api)
   │  Client::submit / open_session / append_session / recv
   ▼
Coordinator ── NewRequest ──► Stage[preprocessing] ──► Stage[tts_engine] ──► Stage[vocoder] ──┐
   ▲                          inbox + thread           inbox + thread        inbox + thread    │
   └──────────────────────────── StreamMessage / CompleteMessage ◄─────────────────────────────┘
```

| vwedjat | sglang-omni | Role |
|---|---|---|
| `PipelineRunner` (`pipeline/runner.cpp`) | `MultiProcessPipelineRunner` | Builds the stages from `PipelineConfig`, starts and stops their threads |
| `Coordinator` (`pipeline/coordinator.cpp`) | `Coordinator` | Request ids and state (pending → running → completed / failed / aborted); sends input to the entry stage; collects `StreamMessage` / `CompleteMessage`; broadcasts aborts |
| `Stage` (`pipeline/stage.cpp`) | `Stage` | Inbox + scheduler + `ModelRunner` + event-loop thread; routes output to the next stage or the Coordinator |
| `Scheduler` (`scheduling/`) | `SimpleScheduler`, `OmniScheduler`, ... | Picks which requests run together; owns slots and phases |
| `ModelRunner` | `ModelRunner` | Model code of one stage: `run_batch(batch, inputs)` |
| `Client` (`pipeline/client.cpp`) | `Client` | What the server (or an app) calls: `submit`, `open_session` / `append_session` / `close_session`, `recv`, `abort` |
| `serve/openai_api`, `serve/protocol`, `serve/launcher` | same | HTTP routes, request schemas, server lifecycle |

Each stage thread runs this loop:

```
while (running) {
    messages = inbox.get_all(block = idle)     // sleeps only when there is nothing to do
    process_input_requests(messages)           // new requests, input chunks, aborts
    if (scheduler.next_batch(batch)) {
        outputs = model_runner.run_batch(batch, inputs)
        route(outputs)                         // next stage's inbox, or the Coordinator
        scheduler.commit(batch)
    }
}
```

The loop never waits on IO. Other threads only put messages into its inbox, and
routing is a direct put. When there is no work, the thread sleeps on a condition
variable and wakes within microseconds of a new message, so an idle server uses no CPU.

Terms:
- **Request:** one client request. It flows through every stage. Each stage's output is
  a `StagePayload` (PCM, tokens or text), which becomes the next stage's input.
- **Slot:** a request owns a slot in each stage, which is the index of its state
  (KV cache, conv cache, LSTM state) in the model runner. A runner resets the slot when
  it sees `item.pos == 0`.
- **Units:** what schedulers count. These are PCM samples, tokens or text bytes,
  depending on the stage.
- **Errors:** if a model runner throws, only the requests in that batch fail. The
  Coordinator aborts them in every stage, and the other requests keep running.

### Schedulers

| Scheduler | Used for | What it picks |
|---|---|---|
| `SimpleScheduler` | Preprocessing, one-shot encoders | Whole closed requests, in arrival order |
| `SessionScheduler` | Streaming ASR (cache-aware encoder) | One fixed chunk per session per step, round-robin; only same-length chunks share a batch |
| `OmniScheduler` | Autoregressive LLMs | One decode token per request first, then chunked prefill with the remaining budget |
| `StreamingVocoderScheduler` | Tokens → audio | A small first chunk for low latency, bigger chunks after, round-robin |

### Models

| Model | Pipeline | Network files |
|---|---|---|
| Nemotron 3.5 ASR Streaming 0.6B (`nemotron-asr`) | `asr` [session] | `encoder.cpp`, `decoder.cpp` |
| CosyVoice3 (`cosyvoice3`) | `preprocessing` [simple] → `tts_engine` [omni] → `vocoder` [streaming_vocoder] | `frontend.cpp`, `llm.cpp`, `flow.cpp`, `hift.cpp` |

The stage names are the same as in sglang-omni's `nemotron3_5_asr` and `fun_cosyvoice3`.

Checkpoints:
- **Nemotron, GGUF:** NVIDIA publishes `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` in
  [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b),
  written by [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) `conversion/asr.py`.
  Other GGUFs of this model on Hugging Face use other schemas and do not load.
- **Nemotron, safetensors:** hparams only. The official `model.safetensors` uses transformers names and config (TODO).
- **CosyVoice3:** has no upstream export. The keys in `cosyvoice3.cpp` define what our converter must write.

## Layout

```
include/vwedjat/            public API
  proto.hpp                   StagePayload, OmniRequest, RequestState, StreamItem
  config.hpp                  PipelineConfig, StageConfig
  scheduler.hpp               Scheduler, Request, ScheduleBatch, SchedulerKind, SchedulerParams
  model_runner.hpp            ModelRunner, ModelRunnerOutput
  model.hpp                   Model, load_model(), devices
  pipeline.hpp                PipelineRunner
  client.hpp                  Client
  serve.hpp                   ServerArgs, launch_server()
src/
  core/                       ModelLoader: hparams + weights from GGUF / safetensors, ggml devices
  scheduling/                 one file per scheduler
  pipeline/                   PipelineRunner, Coordinator, Stage, Client, StagePayload, messages
  serve/                      launcher, openai_api, protocol, audio (WAV)   (library vwedjat_serve)
  models/
    registry.cpp              list of supported models
    <name>/
      <name>.cpp              hparams, pipeline_config(), one ModelRunner per stage, load_<name>()
      <name>.hpp              Params + network classes, shared inside the folder
      <network>.cpp           one file per network
tools/cli/                    the vwedjat command: serve, inspect, devices
tests/                        scheduler, pipeline (threaded), model loading, WAV
cmake/                        ggml, nlohmann_json, cpp-httplib
```

The engine (library `vwedjat`) takes and returns mono float PCM. File formats (WAV) and
HTTP live in `serve/` (library `vwedjat_serve`), so an app that embeds the engine
does not pull them in.

Only `include/vwedjat/` is public. Code in `src/` includes it as `<vwedjat/...>`, and
includes internal headers as `"pipeline/..."` or `"models/..."`.

## Development

### Add a model

1. Create `src/models/<name>/` and copy the layout of an existing model:
   - `<name>.hpp`: `Params` and one class per network, in `namespace vwedjat::<name>`.
   - One `.cpp` per network (`encoder.cpp`, `llm.cpp`, ...).
   - `<name>.cpp`:
     - hparams declared as `Key{"gguf.key", "config.json.path"}`, so both formats load through one path;
     - `matches()`;
     - one `ModelRunner` per stage;
     - the `Model` class, whose `pipeline_config()` lists the stages and their schedulers and
       whose `create_model_runner()` builds the runners;
     - `load_<name>()` at the end.
2. In `src/models/registry.cpp`, declare `load_<name>` and add it to `kModels`.
3. List the new `.cpp` files in `src/CMakeLists.txt`.
4. In `tests/test_models.cpp`, add a fake checkpoint and check that it is detected.

When two models share a block (attention, conformer, conv), move it to `src/layers/`.
The pipeline, Client and server need no change for a new model.

### Add a scheduler

1. Add a class in `src/scheduling/` that derives from `Scheduler` and implements `select()`.
   Override `generates()` if requests decode after their input ends.
2. Add a value to `SchedulerKind` and handle it in `to_string()` and `make_scheduler()`.
3. Add a case to `tests/test_scheduler.cpp`.

### Port code from another project

Rewrite networks as plain ggml graph code in this layout; don't vendor another
project's runtime. Keep the original license header on every ported file.

Nemotron ASR comes from NeMo-Speech.cpp (Apache-2.0). Port only its stock-ggml path,
skipping the `NEMO_SPEECH_CUDA_FAST_PATHS` code:

| vwedjat | NeMo-Speech.cpp |
|---|---|
| `nemotron_asr/encoder.cpp` | `src/asr/encoder/fastconformer.cpp`, `rel_pos_attention.cpp`, `cache_aware_encoder.cpp` |
| `nemotron_asr/decoder.cpp` | `src/asr/decoders/rnnt_modules.cpp`, `rnnt_greedy_decoder.cpp` |
| `nemotron_asr/features.cpp` (new) | `src/asr/features/fe.cpp`, CPU path |

To check correctness, compare the tokens from our build with theirs on the same GGUF.

### Conventions

- Follow sglang-omni's names for runtime concepts.
- C++17. Build cleanly with `-Wall -Wextra -Wpedantic`.
- Errors: throw `std::runtime_error` for bad input and checkpoints, and `std::logic_error`
  for code that is not implemented yet.
- Every change keeps `ctest` green. Add tests next to the feature.
- Unfinished code is a `// TODO:` that says what is missing.

## Roadmap

In dependency order:

1. **Weight loading.** Done: `ModelLoader` (`src/core/model_loader.hpp`) puts the tensors a model
   declares on one device and checks names, shapes and sizes. Next: a per-slot state pool in each network.
2. **Nemotron ASR.**
   - Add `first_chunk` support to `SessionScheduler`.
   - Port the log-mel features, encoder and RNNT decoder (see the table above).
   - Detokenize with `asr.tokenizer.vocab`.
   - After this, `/v1/audio/transcriptions` works.
3. **CosyVoice3.**
   - Write a converter script (GGUF + safetensors).
   - Implement frontend, LLM (KV cache), flow and HiFT.
   - After this, `/v1/audio/speech` works.
4. **Server.**
   - Resampling, then mp3/opus output.
   - Voices.
   - WebSocket `/v1/realtime` for live microphone ASR, which maps onto `open_session` /
     `append_session`.
5. **Runtime.**
   - Overlap scheduling: build the next batch while the current one runs.
   - Optionally, stages in separate processes, as in sglang-omni.
