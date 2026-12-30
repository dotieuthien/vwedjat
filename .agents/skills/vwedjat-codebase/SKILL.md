---
name: vwedjat-codebase
description: Use for coding, debugging, testing and documenting vwedjat. Covers C++ conventions, model and scheduler implementation, ggml, benchmarks and verification.
---

# Working in the vwedjat codebase

Use this guide for implementation. For architectural decisions or a design review, consult [principal-architect](../principal-architect/SKILL.md).

## Start with the repository

Read [AGENTS.md](../../../AGENTS.md) for the build, contribution rules and known pitfalls. Consult [system design](../../../docs/README.md) and [model integration](../../../docs/model-integration.md) for the relevant runtime, model or scheduler recipe. Check the branch and working diff before editing. Preserve unrelated work. Ask before publishing or starting paid infrastructure when authorization is missing.

## Adding a model

Keep shared core changes out of model PRs. If the model needs a runtime extension, submit it in a separate PR and link it as a dependency.

Before writing code, follow the [model integration workflow](references/adding-a-model.md). Identify the smallest end-to-end path, any missing runtime support and how to verify it against the reference. Use the same workflow when extending a partial port.

## Where to change code

| Area | Entry points | Check |
| --- | --- | --- |
| Checkpoints and models | src/models/registry.cpp, src/models/<model>/, tools/convert/ | Detection, tensor names, layout, dtype, shape and supported variants |
| Shared operators | src/layers/, src/core/ | Buffer lifetime, backend support, numerical tolerance |
| Stage policy | Model pipeline_config(), create_scheduler(), create_model_runner() | Stage order, input units, per-model hooks and defaults |
| Request lifecycle | src/pipeline/, src/scheduling/, include/vwedjat/ | Admission, slot reuse, cancellation, completion and shutdown |
| HTTP and WebSocket | src/serve/ | Model capabilities, input validation, streaming events, error paths |
| Performance | benchmarks/, tests/, site/docs/benchmarking/ | Workload, measurement window, resource scope, regressions |
| Documentation and blogs | docs/, site/docs/, site/blog/, site/assets/ | Commands, links, measured data and diagrams agree with code |

## Model and runtime contracts

Follow a request from pipeline_config() to the scheduler, runner and client. State what each stage consumes and emits. For example, Zipformer offline combines feature extraction with its encoder. Nemotron streaming has a separate features stage before encoder and decoder. Inspect the model before generalizing either arrangement.

For a new model, declare capabilities, supported checkpoint variants, required and optional tensors, and a scheduler subclass for each stage. Preserve loader checks and license notices. Compare a port with the reference on the same inputs and document the reference revision. Share blocks in src/layers/ when a second model uses them.

## C++ implementation

- Use C++17. Public headers live under `include/vwedjat/` and use `<vwedjat/...>`. Include internal headers by their source-relative names. Keep the build portable across GCC, Clang and MSVC.
- Use the model and stage prefixes for concrete classes. Match the stage names in pipeline configuration, factories, tests and metrics. Mark overrides explicitly. Delegate to the core implementation when it already does the work.
- Use `std::runtime_error` for invalid inputs and checkpoints. Include the failing path or key and expected and actual values. Reserve `std::logic_error` for implementation errors. Explain the reason for a non-obvious constraint in a comment.
- Declare weights with `ModelLoader::require` or `optional` in ggml dimension order. Check supported variants before inference. Preserve completeness checks and ported license headers.

## Implementing schedulers

Read [the scheduler implementation guide](references/schedulers.md) when adding or modifying a stage. It covers subclass naming, factories, configuration, hook selection and regression tests. Check the resolved stage parameters on each execution path.

- Keep HTTP, WAV and admission in src/serve. Follow mono PCM and feature units across the pipeline. Check actual engine overrides in src/pipeline/engine_args.cpp.
- Model-specific policy belongs in src/models/<model>. Extend the scheduler of that stage. Keep lifecycle, slots, queue ownership and cancellation in the shared runtime. Isolate shared changes for their own review. Prefer a default hook with no work for unaffected models.
- Distinguish active slots, selected batch items, useful frames and graph calls. Reserve state by slot, reset it on reuse and bound memory by the configured limits. Avoid per-request metric labels and unnecessary copies across CPU and device.
- Offline batches pay for padding. Test fixed lengths, mixed lengths, an outlier at the head and ongoing arrivals. Verify oldest-ready progress, deterministic ties, budgets, and output equivalence to standalone inference.
- Streaming caches impose per-stream dependencies. Test a lagging session under sustained arrivals, silence, partial chunks, end-of-stream flush, abort and reuse. Check per-stream progress as well as aggregate throughput.

## Running performance checks

Use metrics::Span for runtime work, vwedjat bench for model throughput and python -m benchmarks for serving. Read the current CLI help before choosing flags. Keep scratch files and checkpoints outside the diff.

1. Record revision and local patch, device, precision, model, dataset, seed, client placement, limits and workload. Compare baseline and candidate on the same host, one server at a time.
2. For offline ASR, run burst at uniform and mixed durations, then sustain with an explicit speech ratio. Report P95 latency or delay, RTFx, WER, failures and actual batch sizes. Repeat near the knee. A single successful run sets a lower bound for that run only.
3. For streaming, distinguish utterance sessions from paced continuous audio. Report offered, received and processed audio, backlog trend, slowest stream, P95 first text and final latency separately. A successful drain cannot prove sustained processing.
4. Report server mean CPU in cores, sampled peak RSS in MiB, GPU utilization and device VRAM in MiB over the measured window. Check CLI support before using `--server-pid` and only use it for a local server. Identify the GPU and other processes. Missing samples are unknown. Keep client CPU separate. Compare idle and loaded footprints when memory is the goal.
5. Explain the measured bottleneck, change one variable, and check correctness and resource regressions before accepting a speedup. Keep measured results separate from estimates. Record skipped checks.

## Verification and handoff

- For fixes, reproduce the failure and add a test that catches it. For behavior changes, cover the new path and unchanged defaults.
- For C++ changes, run `cmake --build --preset cpu-debug` and `ctest --preset cpu-debug`. For model changes, run the applicable real-checkpoint tests and check whether optional cases were skipped. For benchmark changes, run `python -m unittest benchmarks.test_benchmarks`.
- For site changes, preview with `python3 -m http.server 8000 --directory site`. Check changed pages, navigation, desktop/mobile layouts and both themes. Keep historical measurements tied to the code and workload that produced them.
- Report changes, checks, known limitations and untested devices. Include reproduction commands for performance claims. Never invent missing metrics. Before a PR, review the complete diff against the intended base. Separate shared runtime changes from model policy. Follow vkong-cli for paid machines.
