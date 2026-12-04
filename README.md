# vwedjat

C++17 / [ggml](https://github.com/ggml-org/ggml) runtime for on-device voice models.

- **Serving model:** like [sglang-omni](https://github.com/sgl-project/sglang-omni).
  A model is a pipeline of stages, and each stage runs behind a scheduler that
  fits its workload (streaming chunks, continuous batching, ...).
- **Build:** like [llama.cpp](https://github.com/ggml-org/llama.cpp). Devices are
  ggml options, with one CMake preset per device.
- **Checkpoints:** GGUF, or safetensors + `config.json`, through the same loading code.

## Status

The repo is a skeleton. Infrastructure works; model compute is still TODO.

| Part | State |
|---|---|
| Build, CMake presets, CI (Linux / macOS / Windows, CPU) | done |
| Checkpoint reading: GGUF and safetensors headers, hparams | done |
| Schedulers: `fifo`, `stream`, `continuous`, `vocoder_stream` | done, tested |
| Pipeline: sessions flowing through stages | done, tested (unit counts only) |
| Model detection + pipeline layout for Nemotron ASR, CosyVoice3 | done |
| Payloads between stages (PCM, mel, tokens, text) | **TODO** |
| Weight loading onto a ggml backend | **TODO** |
| Network compute (every `forward`) | **TODO** |

See [Roadmap](#roadmap) for the order of work.

## Build

Requirements:
- CMake 3.21+
- a C++17 compiler
- Ninja (optional)
- the device's SDK when building for a GPU (CUDA, Vulkan, ROCm)

```sh
cmake --preset cpu-release          # configure, ggml is fetched on first run
cmake --build --preset cpu-release  # build
ctest --preset cpu-release          # run the tests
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

You can add ggml options on top of any preset, for example:

```sh
cmake --preset cuda-release -DCMAKE_CUDA_ARCHITECTURES=89
```

Put personal presets in `CMakeUserPresets.json`. It is git-ignored.

### Where ggml comes from

Checked in this order:

1. `-DVWEDJAT_USE_SYSTEM_GGML=ON`: an installed libggml
2. `-DVWEDJAT_GGML_SOURCE_DIR=/path/to/ggml`: a local checkout
3. `./ggml`: a vendored copy or submodule
4. otherwise: fetched from GitHub at `VWEDJAT_GGML_GIT_TAG` (default `v1.2.0`)

nlohmann_json is found on the system or fetched the same way.

### Troubleshooting

- **Configure hangs at `Performing Test GGML_MACHINE_SUPPORTS_...`.** This is ggml
  probing CPU features. Add `-DGGML_NATIVE=OFF`.
- **Fetching fails behind a proxy, or you build offline.** Clone ggml once and pass
  `-DVWEDJAT_GGML_SOURCE_DIR`.

## Run

```sh
./build/cpu-release/bin/vwedjat-cli devices
./build/cpu-release/bin/vwedjat-cli inspect model.gguf
./build/cpu-release/bin/vwedjat-cli inspect model_dir/        # config.json + *.safetensors
```

Example output of `inspect`:

```
arch:        cosyvoice3
task:        tts
sample_rate: 24000
pipeline:
  preprocessing [fifo] -> llm
  llm [continuous] -> vocoder
  vocoder [vocoder_stream]
```

## How it works

```
user audio/text
      │  Pipeline::append(session, ...)
      ▼
┌─────────────── Stage ───────────────┐     ┌─────── Stage ───────┐
│ Scheduler ── next_batch() ──► Batch │ ──► │ Scheduler           │ ──► ... ──► user
│      ▲                          │   │     │ StageRunner         │
│   commit()    StageRunner::run()◄┘   │     └─────────────────────┘
└─────────────────────────────────────┘
```

- **Session:** one user request. It flows through every stage of the pipeline.
- **Stage:** a scheduler plus a `StageRunner` (the model code). Each `Pipeline::step()`
  runs one batch per stage. What a stage outputs is the next stage's input.
- **Scheduler:** decides which requests run together. It counts work in *units*,
  whose meaning depends on the stage (samples, mel frames, text tokens or speech tokens).
- **Slot:** each request owns a slot, the index of its cache/state (KV cache, conv cache,
  LSTM state). The runner resets that state when it sees `item.pos == 0`.

### Schedulers

| Kind | Used for | What it picks |
|---|---|---|
| `fifo` | Preprocessing | Whole closed requests, in arrival order |
| `stream` | Cache-aware streaming encoders | One fixed chunk per stream per step, round-robin; only same-length chunks share a batch |
| `continuous` | Autoregressive LLMs | One decode token per request first, then chunked prefill with the remaining budget |
| `vocoder_stream` | Tokens → audio | A small first chunk for low latency, bigger chunks after, round-robin |

### Models

| Model | Pipeline | Network files |
|---|---|---|
| Nemotron 3.5 ASR Streaming 0.6B (`nemotron-asr`) | `asr` [stream] | `encoder.cpp`, `decoder.cpp` |
| CosyVoice3 (`cosyvoice3`) | `preprocessing` [fifo] → `llm` [continuous] → `vocoder` [vocoder_stream] | `frontend.cpp`, `llm.cpp`, `flow.cpp`, `hift.cpp` |

Checkpoints:
- **Nemotron, GGUF:** produced by [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) `convert_model.py`.
- **Nemotron, safetensors:** needs an export script (TODO). NVIDIA ships `.nemo` files, not safetensors.
- **CosyVoice3:** has no upstream export. The keys in `cosyvoice3.cpp` define what our converter must write.

## Layout

```
include/vwedjat/          public API
  model.hpp                 Model, load_model(), make_pipeline(), devices
  pipeline.hpp              Pipeline, StageSpec, StageRunner
  scheduler.hpp             Scheduler, Request, Batch, SchedulerParams
  audio.hpp                 write_wav()
src/
  core/                     ModelFile (GGUF / safetensors + config.json), ggml devices
  scheduling/               one file per scheduler kind
  pipeline/                 Pipeline, Stage
  models/
    registry.cpp            list of supported models
    <name>/
      <name>.cpp            hparams, pipeline(), stage runners, load_<name>()
      <name>.hpp            Params + network classes, shared inside the folder
      <network>.cpp         one file per network
  audio/                    WAV output
tools/cli/                  vwedjat-cli
tests/                      scheduler, pipeline and model loading tests
cmake/                      ggml, nlohmann_json
```

Only `include/vwedjat/` is public. Code in `src/` includes it as
`<vwedjat/...>`, and includes internal headers as `"core/..."` or `"models/..."`.

## Development

### Add a model

1. Create `src/models/<name>/` and copy the layout of an existing model:
   - `<name>.hpp`: `Params` and one class per network, in `namespace vwedjat::<name>`.
   - One `.cpp` per network (`encoder.cpp`, `llm.cpp`, ...).
   - `<name>.cpp`:
     - hparams declared as `Key{"gguf.key", "config.json.path"}`, so both formats load through one path;
     - `matches()`;
     - one `StageRunner` per stage;
     - the `Model` class, whose `pipeline()` lists the stages and their schedulers;
     - `load_<name>()` at the end.
2. In `src/models/registry.cpp`, declare `load_<name>` and add it to `kModels`.
3. List the new `.cpp` files in `src/CMakeLists.txt`.
4. In `tests/test_models.cpp`, add a fake checkpoint and check that it is detected.

When two models share a block (attention, conformer, conv), move it to `src/layers/`.

### Add a scheduler

1. Add a class in `src/scheduling/` that derives from `Scheduler` and implements `select()`.
   Override `generates()` if requests decode after their input ends.
2. Add a value to `SchedulerKind` and handle it in `to_string()` and `make_scheduler()`.
3. Add a case to `tests/test_scheduler.cpp`.

### Port code from another project

Many networks already exist in other ggml projects. Rewrite them as plain ggml
graph code in this layout; don't vendor another project's runtime. Keep the
original license header on every ported file.

Nemotron ASR comes from NeMo-Speech.cpp (Apache-2.0). Port only its stock-ggml
path, skipping the `NEMO_SPEECH_CUDA_FAST_PATHS` code:

| vwedjat | NeMo-Speech.cpp |
|---|---|
| `nemotron_asr/encoder.cpp` | `src/asr/encoder/fastconformer.cpp`, `rel_pos_attention.cpp`, `cache_aware_encoder.cpp` |
| `nemotron_asr/decoder.cpp` | `src/asr/decoders/rnnt_modules.cpp`, `rnnt_greedy_decoder.cpp` |
| `nemotron_asr/features.cpp` (new) | `src/asr/features/fe.cpp`, CPU path |

To check correctness, compare the tokens from our build with theirs on the same GGUF.

### Conventions

- C++17. Build cleanly with `-Wall -Wextra -Wpedantic`.
- Errors: throw `std::runtime_error` for bad input and checkpoints, and `std::logic_error`
  for code that is not implemented yet.
- Every change keeps `ctest` green. Add tests next to the feature.
- Unfinished code is a `// TODO:` that says what is missing.

## Roadmap

In dependency order:

1. **Payloads in the pipeline.** Carry PCM, mel, tokens and text in `Batch` /
   `StageOutput`, next to the unit counts. Every runner needs this.
2. **Weight loading.** Load `ModelFile` tensors into a ggml backend buffer (`ModelFile` TODO)
   and add `Model::load_weights(device)`. Add a per-slot state pool in each network.
3. **Nemotron ASR.**
   - Add `first_chunk` to `StreamScheduler`.
   - Port the log-mel features, encoder and RNNT decoder (see the table above).
   - Detokenize with `asr.tokenizer.vocab`.
   - Add a `vwedjat-cli transcribe` command.
4. **CosyVoice3.**
   - Write a converter script (GGUF + safetensors).
   - Implement frontend, LLM (KV cache), flow and HiFT.
   - Add a `vwedjat-cli synthesize` command.
5. **Serving.** One thread per stage, and an HTTP / streaming API.
