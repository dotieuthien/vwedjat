# Contributing to vwedjat

Start with the [system design](docs/README.md). For a new model, follow the
[model integration contract](docs/model-integration.md) and
[scheduler recipe](docs/model-integration.md#customize-a-scheduler).
See [AGENTS.md](AGENTS.md) for build commands and verification.

## Layout

```
include/vwedjat/            public API
  proto.hpp                   StagePayload, OmniRequest, RequestState, StreamItem
  config.hpp                  PipelineConfig, StageConfig, AudioChunking
  scheduler.hpp               Scheduler (base), Request, ScheduleBatch, SchedulerKind, SchedulerParams
  schedulers.hpp              the core schedulers and their hooks, make_scheduler(), stage_scheduler()
  model_runner.hpp            ModelRunner, ModelRunnerOutput
  model.hpp                   Model, load_model(), devices
  pipeline.hpp                PipelineRunner, EngineArgs, resolve_pipeline_config()
  client.hpp                  Client
  serve.hpp                   ServerArgs, launch_server()
  metrics.hpp                 Prometheus counters / gauges / histograms, Span, Chrome trace
src/
  core/                       ModelLoader: hparams + weights from GGUF / safetensors, ggml devices, metrics,
                              the CPU count for compute threads (affinity and cgroup quota)
  layers/                     blocks shared by models: mel filterbank
  scheduling/                 the Scheduler (request lifecycle), one file per core scheduler, chunked_session.hpp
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
tools/cli/                    the vwedjat command: serve, transcribe, bench, inspect, devices
tools/convert/                checkpoint converters (Python)
benchmarks/                   accuracy and capacity of a running server over HTTP and WebSocket (Python):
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

## Benchmarking

Use `vwedjat bench` for an in-process engine run. Use
[the Python benchmark](benchmarks/__main__.py) against a running server to
measure client latency, queueing and capacity. Install the dependencies from
[requirements.txt](benchmarks/requirements.txt). Run the examples from
the repository root with one compatible server listening on port 8080.

```sh
# Zipformer, synchronized file uploads
python -m benchmarks --mode burst --lengths 5,10,15,30,mixed --concurrency 8,16,32,64

# Zipformer, simulated users with pauses between utterances
python -m benchmarks --mode sustain --speech-ratio 0.5 --concurrency 64,128,256

# Nemotron, continuous audio paced in real time
python -m benchmarks --mode realtime --concurrency 16,32,64
```

For burst, compare the same clip distribution and report completion latency
per load. For sustain, state the speech ratio or arrival rate. For realtime,
report first-text and final latency separately and check backlog, failed
streams and drain time. Record warm-up and measured duration. A short run
only establishes behavior over that interval.

Pass `--server-pid <pid>` for local server CPU and sampled peak RSS. Record
device memory, utilization and power when available. Keep missing counters
explicit. Record the checkpoint, server command, hardware, WER and failures
alongside throughput and P95. See [benchmark modes](site/docs/benchmarking/index.html)
for the workload definitions.

## Port code from another project

Rewrite networks as plain ggml graph code in this layout; don't vendor another
project's runtime. Keep the original license header on every ported file, and note
that the file was modified.

## Conventions

- Follow sglang-omni's names for runtime concepts.
- C++17. Build cleanly with `-Wall -Wextra -Wpedantic`.
- Errors: throw `std::runtime_error` for bad input and checkpoints, `NotImplemented` for
  code that is not written yet, and `std::logic_error` for a caller that breaks a contract.
- Every change keeps `ctest` green. Add tests next to the feature.
- Unfinished code is a `// TODO:` that says what is missing.

## Release

A release is a tag `v<version>` on `main`, where `<version>` is the one in
`CMakeLists.txt` (`project(vwedjat VERSION ...)`):

```sh
git checkout main && git pull
version=$(sed -nE 's/^project\(vwedjat VERSION ([0-9.]+).*/\1/p' CMakeLists.txt)
test -n "$version" && git tag "v$version" && git push origin "v$version"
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
tag and the release. Set `run_id` to the successful Release workflow run ID and
`version` to the matching project version without the leading `v`. Choose this
path before creating a tag manually.

```sh
gh workflow run publish.yml --ref main -f run_id="$run_id" -f tag="v$version"
```

Its packages report the commit the run built (for a pull request, its merge commit), not the
tag's.
