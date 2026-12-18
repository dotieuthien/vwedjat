# Development

For contributors: how the runtime works, where the code lives, how to add a model or a
batch policy, and the conventions. Coding agents: see also [AGENTS.md](../AGENTS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/overview-dark.svg">
  <img alt="vwedjat architecture: clients (OpenAI SDK, the web UI, a live microphone) call vwedjat serve; for each model a Coordinator sends requests through its stages, one thread each; in a stage the Scheduler keeps the requests, the BatchPolicy picks each batch and the ModelRunner runs it as ggml graphs on CPU, CUDA or Metal; results stream back the same way. Nemotron ASR has three stages, drawn as one box; CosyVoice3 TTS three." src="images/overview-light.svg">
</picture>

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
| `Scheduler` (`scheduling/scheduler.cpp`) | `SessionScheduler`, ... (their bookkeeping) | Request lifecycle, the same for every model: slots, input received and closed, Prefill → Decode, finish / cancel / commit |
| `BatchPolicy` (`batch_policy.hpp`) | `SessionScheduler`, ... (their batch selection); Nemotron's `NemotronBatchEngine` | Which ready requests run together, and how long to wait for more; a default per `SchedulerKind`, or the model's own |
| `ModelRunner` | `ModelRunner` | Model code of one stage: `run_batch(batch, inputs)` |
| `Client` (`pipeline/client.cpp`) | `Client` | What the server (or an app) calls: `submit`, `open_session` / `append_session` / `close_session`, `recv`, `abort` |
| `serve/openai_api`, `serve/protocol`, `serve/launcher` | same | HTTP routes, request schemas, server lifecycle |
| `serve/transcription_chunking` | same | Long uploads to `/v1/audio/transcriptions`: split at quiet points into chunks, each a request of its own, texts joined; for models whose `PipelineConfig::audio_chunking` is enabled, with its limits |
| `serve/admission` | `max_running_requests`, `max_queued_requests` | Per model: requests in the pipeline at once, how many more wait in arrival order, HTTP 503 past both |

Each stage thread runs this loop:

```
while (running) {
    messages = inbox.get_all(block = idle)     // sleeps only when there is nothing to do, or as
                                               // long as the batch policy waits for more input
    process_input_requests(messages)           // new requests, input chunks, aborts
    if (scheduler.next_batch(batch)) {         // asks the stage's BatchPolicy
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
  a `StagePayload` (PCM, tokens, text, or features: frames a model passes between two of
  its own stages), which becomes the next stage's input.
- **Slot:** a request owns a slot in each stage, which is the index of its state
  (KV cache, conv cache, LSTM state) in the model runner. A runner resets the slot when
  it sees a request id the slot did not hold before (`SlotRequests`).
- **Units:** what schedulers and batch policies count. These are PCM samples, tokens or text bytes,
  depending on the stage.
- **Errors:** if a model runner throws, only the requests in that batch fail. The
  Coordinator aborts them in every stage, and the other requests keep running.

### Batch policies

A stage's `Scheduler` keeps its requests; its `BatchPolicy` picks each batch. A model
names a default per stage (`StageConfig::scheduler`, after sglang-omni's schedulers)
or brings its own (see "Add a batch policy"). The Coordinator above the stages routes
requests and does not batch.

| `SchedulerKind` | Default policy | Used for | What it picks |
|---|---|---|---|
| `Simple` | `SimplePolicy` | Preprocessing, one-shot encoders | Whole closed requests, in arrival order |
| `Session` | `SessionPolicy` | Streaming ASR (cache-aware encoder) | One fixed chunk per session per step, round-robin; the runner groups the chunks it can run as one graph |
| `Omni` | `OmniPolicy` | Autoregressive LLMs | One decode token per request first, then chunked prefill with the remaining budget |
| `StreamingVocoder` | `StreamingVocoderPolicy` | Tokens → audio | A small first chunk for low latency, bigger chunks after, round-robin |

None of the defaults waits: a batch runs as soon as something is ready.

### Models

| Model | Pipeline | Network files |
|---|---|---|
| Nemotron 3.5 ASR Streaming 0.6B (`nemotron-3.5-asr-streaming`) | `features` [nemotron_frames] → `encoder` [nemotron_chunks] → `decoder` [nemotron_chunks] | `encoder.cpp`, `decoder.cpp` |
| Parakeet TDT 0.6B v3 (`parakeet-tdt-asr-offline`) | `features` [simple] → `encoder` [parakeet_padded] → `decoder` [simple] | `encoder.cpp`, `decoder.cpp` |
| Fun-CosyVoice3 0.5B (`cosyvoice-3-tts-streaming`) | `preprocessing` [simple] → `tts_engine` [omni] → `vocoder` [streaming_vocoder] | `frontend.cpp`, `llm.cpp`, `flow.cpp`, `hift.cpp` |

CosyVoice3's stage names are the same as in sglang-omni's `fun_cosyvoice3`. sglang-omni runs
Nemotron as one `asr` stage; here its mel front end, encoder and decoder are a stage each, so that
the CPU work of the first and the last does not hold back the encoder's thread. sglang-omni
also has a second model path for uploaded files, which encodes a whole file in one call. Here a
file and a live stream take the same path: a stream that has several chunks waiting gives up to
32 of them to one encoder call, and the caches carry it into the next.

Parakeet TDT takes whole utterances: its encoder attends over all the frames of one, so a
request runs once its audio is complete, and the server splits long uploads into chunks
(`audio_chunking`). Requests in flight share an encoder call, padded to the longest; masks keep
the padding out of the convolutions and the attention, so that an utterance gives what it gives
alone. Its batch policy puts requests of similar length together, the oldest waiting one always
among them, so that little of a call is padding. The TDT head predicts with each token how many
frames it spans, and the greedy search moves on by that many; predictor and joint network run as
one graph a round.

Checkpoints:
- **Nemotron, GGUF:** NVIDIA publishes `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` in
  [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b).
  Other GGUFs of this model on Hugging Face use other schemas and do not load.
- **Nemotron, safetensors:** the same repo's `model.safetensors` (F32) with transformers'
  `config.json`, `processor_config.json` and `tokenizer.json`. Its tensors are renamed to the
  GGUF names (`hf_tensor_names()`); every weight matches the GGUF's within Q8_0 rounding, and
  the transcripts match (`tests/test_nemotron.cpp`).
- Neither Nemotron checkpoint needs to store the positional encoding or the mel filterbank:
  the model computes both, as transformers does. NVIDIA's GGUF stores them; they are ignored.
- **Parakeet TDT, GGUF:** NVIDIA's `parakeet-tdt-0.6b-v3.q8_0.gguf` in
  [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), the same
  schema as Nemotron's with `asr.head_type = tdt`.
- **Parakeet TDT, safetensors:** the same repo's `model.safetensors` (F32) with transformers'
  configs (`ParakeetForTDT`). Every weight matches the GGUF's within Q8_0 rounding
  (`tests/test_parakeet.cpp`). Its positional encoding and mel filterbank are computed too.
- **CosyVoice3:** has no upstream export. The keys in `cosyvoice_3_tts_streaming.cpp` define what our converter must write.

## Layout

```
include/vwedjat/            public API
  proto.hpp                   StagePayload, OmniRequest, RequestState, StreamItem
  config.hpp                  PipelineConfig, StageConfig, AudioChunking
  scheduler.hpp               Scheduler, Request, ScheduleBatch, SchedulerKind, SchedulerParams
  batch_policy.hpp            BatchPolicy, the default policies, stage_batch_policy()
  model_runner.hpp            ModelRunner, ModelRunnerOutput
  model.hpp                   Model, load_model(), devices
  pipeline.hpp                PipelineRunner
  client.hpp                  Client
  serve.hpp                   ServerArgs, launch_server()
  metrics.hpp                 Prometheus counters / gauges / histograms, Span, Chrome trace
src/
  core/                       ModelLoader: hparams + weights from GGUF / safetensors, ggml devices, metrics,
                              the CPU count for compute threads (affinity and cgroup quota)
  layers/                     blocks shared by models: mel filterbank, log-mel front end, relative
                              positions of a conformer's attention, LSTM cell
  scheduling/                 the Scheduler (request lifecycle), one file per default batch policy
  pipeline/                   PipelineRunner, Coordinator, Stage, Client, StagePayload, messages
  serve/                      launcher, openai_api, protocol, audio (WAV), model_source (Hugging Face
                              downloads), webui/index.html (the page at GET /, embedded by
                              cmake/embed.cmake)   (library vwedjat_serve)
  models/
    registry.cpp              list of supported models
    <name>/
      <name>.cpp              hparams, pipeline_config(), one ModelRunner per stage, load_<name>()
      <name>.hpp              Params + network classes, shared inside the folder
      <network>.cpp           one file per network
tools/cli/                    the vwedjat command: serve, bench, inspect, devices
tools/convert/                checkpoint converters (Python)
benchmarks/                   accuracy and capacity of a running server over HTTP (Python):
                              datasets, WER, load modes, report; test_benchmarks.py
tests/                        scheduler, pipeline (threaded), model loading, graphs, layers, CPU count, WAV, metrics, downloads
examples/monitoring/          Prometheus + Grafana with the vwedjat dashboard
examples/vkong/               build, benchmark and serve on a rented GPU
cmake/                        ggml, nlohmann_json, cpp-httplib (+ OpenSSL), embed.cmake
```

The engine (library `vwedjat`) takes and returns mono float PCM. File formats (WAV) and
HTTP live in `serve/` (library `vwedjat_serve`), so an app that embeds the engine
does not pull them in.

Only `include/vwedjat/` is public. Code in `src/` includes it as `<vwedjat/...>`, and
includes internal headers as `"pipeline/..."` or `"models/..."`.

## Metrics

The runtime always records Prometheus metrics (atomic counters, cheap enough to keep on).
Names start with `vwedjat_` and carry a `model` label, plus `stage` (and `span`) where
they apply:

| Metric | Type | |
|---|---|---|
| `vwedjat_num_requests_total`, `vwedjat_num_failed_requests_total`, `vwedjat_num_aborted_requests_total` | counter | Requests |
| `vwedjat_num_active_requests` | gauge | Requests in the pipeline |
| `vwedjat_time_to_first_output_seconds` | histogram | Submit to the first output: text for ASR, audio for TTS |
| `vwedjat_final_latency_seconds` | histogram | End of the input to the last output; for streaming ASR, end of speech to final text |
| `vwedjat_e2e_request_latency_seconds` | histogram | Submit to the last output |
| `vwedjat_audio_input_seconds_total`, `vwedjat_audio_output_seconds_total`, `vwedjat_text_{input,output}_bytes_total` | counter | Work done; their rate is the throughput in x real time |
| `vwedjat_stage_batch_latency_seconds`, `vwedjat_stage_batch_size` | histogram | One `run_batch` of a stage |
| `vwedjat_stage_busy_seconds_total` | counter | Time in `run_batch`; its rate is the stage's busy fraction |
| `vwedjat_stage_running_reqs`, `vwedjat_stage_queue_reqs`, `vwedjat_stage_max_slots` | gauge | Requests holding / waiting for a slot |
| `vwedjat_model_span_seconds` | histogram | A step of the model code (`span` label), timed with `metrics::Span` |
| `vwedjat_engine_load_weights_time` | gauge | Seconds to load the checkpoint |

Model code times its steps with a span; it lands in `vwedjat_model_span_seconds` and in
the trace:

```cpp
#include <vwedjat/metrics.hpp>

void Encoder::forward(...) {
    metrics::Span span("encoder");
    ...
}
```

Benchmarks and the Grafana dashboard: see the README.

## Add a model

Name a model after its Hugging Face repo, without the size, and say how it runs:
`<family>_<version>_<task>_<streaming|offline>`. Folder and C++ namespace use `_`; the id
`arch()` returns (the model id of the API) uses `-` and keeps the version's dot. Example:
[nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
is `src/models/nemotron_3_5_asr_streaming/`, `vwedjat::nemotron_3_5_asr_streaming`, `nemotron-3.5-asr-streaming`.
The `streaming` / `offline` part tells which kind of scheduling the model needs.

1. Create `src/models/<name>/` and copy the layout of an existing model:
   - `<name>.hpp`: `Params` and one class per network, in `namespace vwedjat::<name>`.
   - One `.cpp` per network (`encoder.cpp`, `llm.cpp`, ...).
   - `<name>.cpp`:
     - hparams declared as `Key{"gguf.key", "config.json.path"}`, so both formats load through one
       path. A value in another JSON file of the folder is `"processor_config.json:feature_extractor.n_fft"`;
       a map (vocab, language ids) is `get_str_int_map()`;
     - `matches()`;
     - one `ModelRunner` per stage. It runs its graphs with a `GraphRunner` (`core/graph.hpp`).
       A runner that repeats a few graph shapes gives each a key in `begin(key, max_nodes)`:
       a key keeps its own graph memory, which a CUDA graph needs to be replayed, and its
       graph stays allocated: while `generation(key)` is unchanged it is computed again
       without building it. The memory adds up over the keys (`bytes()`, `release()`);
     - the `Model` class, whose `pipeline_config()` lists the stages and their default batch policies and
       whose `create_model_runner()` builds the runners. An ASR model that takes whole utterances enables
       `audio_chunking` (and sets its limits), so the server splits long uploads instead of running
       them whole;
     - `load_<name>()` at the end.
   - One set of tensor names, the GGUF's when there is a GGUF. A safetensors checkpoint
     that names them otherwise is mapped with `ml.rename(Format::Safetensors, rules)`
     (regex rules, before the first `require`). Shapes may differ by dimensions of size 1.
   - What the reference computes rather than stores (positional encodings, mel filterbanks)
     is computed here too, with `ml.computed(name, shape, data)` for device tensors. If a
     checkpoint also stores it, `ignore_prefix` it and test that the two agree.
2. In `src/models/registry.cpp`, declare `load_<name>` and add it to `kModels`.
3. List the new `.cpp` files in `src/CMakeLists.txt`.
4. In `tests/test_models.cpp`, add a fake checkpoint and check that it is detected.

When two models share a block (attention, conformer, conv), move it to `src/layers/`.
The pipeline, Client and server need no change for a new model.

## Add a batch policy

A model that batches differently from the defaults (waits a few milliseconds for a
fuller batch, groups requests by shape, caps the batch at the sizes a graph was
captured for) writes its own policy in its folder; the framework does not change.

A policy sees a `Request`, not the runner's state. When the shape of an item depends
on that state, the runner groups the batch itself in `run_batch()` and runs one graph
per group: Nemotron's streams have different numbers of chunks waiting, which only
its runner knows. `vwedjat_stage_batch_size` then counts the
scheduler's batch, which can be more than one graph.

1. Derive from `BatchPolicy` (`<vwedjat/batch_policy.hpp>`) and implement `select()`:
   add items to `out` from `ready`, at most one per request. To wait for more input,
   leave `out` empty and return how long to wait at most; the stage calls again by
   then, or as soon as input arrives. `Request::ready_since` says how long a request
   has waited. Override `decodes()` if requests go on to Decode after their input.
2. Return it from `Model::create_batch_policy(stage)` for the stages it applies to;
   the others keep the default of their `SchedulerKind`.
3. Test it in `tests/test_scheduler.cpp` with explicit times (`next_batch(batch, &wait, now)`).

The scheduler checks what a policy picks: a request that is not ready, picked twice,
in the wrong phase, or given more units than it has pending is a `std::logic_error`.

A policy useful to several models becomes a default: a `SchedulerKind` value, a class
in `src/scheduling/`, and a case in `make_batch_policy()`.

## Port code from another project

Rewrite networks as plain ggml graph code in this layout; don't vendor another
project's runtime. Keep the original license header on every ported file, and note
that the file was modified.

## Conventions

- Follow sglang-omni's names for runtime concepts.
- C++17. Build cleanly with `-Wall -Wextra -Wpedantic`.
- Errors: throw `std::runtime_error` for bad input and checkpoints, and `std::logic_error`
  for code that is not implemented yet and for a caller that breaks a contract.
- Every change keeps `ctest` green. Add tests next to the feature.
- Unfinished code is a `// TODO:` that says what is missing.

## Release

A release is a tag `v<version>` on `main`, where `<version>` is the one in
`CMakeLists.txt` (`project(vwedjat VERSION ...)`):

```sh
git checkout main && git pull
git tag v0.0.1 && git push origin v0.0.1
```

`.github/workflows/release.yml` then builds the presets `release-macos-arm64`,
`release-linux-x64` and `release-linux-x64-cuda`, runs the tests, packs each `build/<preset>/bin`
(the binary and ggml's libraries, found next to it through the rpath; the CUDA runtime goes in
a package of its own, `cudart-vwedjat-linux-x64-cuda12`, unpacked into the same folder), runs the
unpacked binary away from the build tree and checks that every library it loads is in the package
or the system's (glibc, libstdc++, libgcc, libgomp, the NVIDIA driver), and publishes a GitHub
release with the packages and `SHA256SUMS`. A tag that does not match the version stops
the workflow. A pull request that touches the build runs the same jobs without publishing.

The CI machines have no GPU: before releasing, run the CUDA package of the pull request's run on a
GPU (`vwedjat devices`, one transcription). To release again, raise the version in a pull
request, merge it, and tag.

To publish the packages a run already built instead of building them again (the CUDA package
takes an hour), run `.github/workflows/publish.yml` on `main` with that run's id; it creates the
tag and the release:

```sh
gh workflow run publish.yml --ref main -f run_id=<Release run id> -f tag=v0.0.1
```

Its packages report the commit the run built (for a pull request, its merge commit), not the
tag's.
