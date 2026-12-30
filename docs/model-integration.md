# Model integration

A new model defines a pipeline of independently scheduled stages. The shared
runtime owns request routing, queues, threads, admission and completion.
The model owns input semantics, batching policy, network execution and state.
Keep the implementation under `src/models/<name>/` and register its loader
and source files. Support for a new model should leave existing models'
behavior and costs unchanged.

Keep shared runtime changes out of the model PR. If existing hooks cannot
express the required behavior, propose a separate core PR with regression
tests for affected models and link it as a dependency of the model PR.

## Choose the task and supported operations

`Model::task()` selects the engine limits. `Model::capabilities()` declares
which operations the server may route to this model. The input contract
determines which capabilities to declare, independently of stage count.

| Model | Task | Supported input | API capability names |
| --- | --- | --- | --- |
| Zipformer offline, Cohere | ASR | Complete recording | `transcription` |
| Nemotron | ASR | Complete recording or live audio before commit | `transcription`, `realtime` |
| CosyVoice3 (in development) | TTS | Text for synthesis | `speech` (declared) |

A streaming model can accept a complete file and consume its chunks in order.
Returning partial text for an upload does not establish live input support.
Full-duplex conversation needs its own capability and session handler even
when it shares a WebSocket URL with transcription. See [serving](serving.md).

## Design each stage before writing the graph

Write one row per stage in the model design or PR. Use the actual unit the
scheduler counts. The example below describes the experimental three-stage Cohere pipeline.
The two-stage implementation computes features inside the encoder.

| Stage | Ready when | Work per item | Limit and policy | Persistent state | Output and completion |
| --- | --- | --- | --- | --- | --- |
| features | Clip input closes | All PCM samples | Simple, isolate overlong clips | CPU feature workspace | Mel floats, then close |
| encoder | Features close | All mel floats | Simple, group by length and bound padded mel floats | Reusable graph workspace | Projected frame floats, then close |
| decoder | Complete source arrives, then a live sequence is ready | Source floats at prefill, one token at decode | Omni, decode first and admit complete sources | Source K/V, text K/V, prompt position and next token per slot | Transcript, stop at EOS or model limit |

For every row, name the input producer, device, runner, scheduler subclass
and consumer. Explain how it handles empty input, the maximum length, end
of input, failure and cancellation. Identify the largest retained buffer and
what bounds it. Document any source or prompt that must be consumed atomically.

## Choose stage boundaries

Create a stage when work can progress independently and needs a different
readiness rule, batching policy or state lifetime. A stage adds a thread,
a queue, slots and a payload handoff. Explain which work it can overlap or
batch differently. A network layer or device change alone is insufficient.

| Decision | Reason |
| --- | --- |
| Zipformer keeps fbank with the encoder | CUDA can execute both in one graph. A queue between them would break that path. |
| Zipformer separates encoder and decoder | The encoder pays for padding to the longest clip. Transducer search consumes unpadded frame sequences. |
| Nemotron separates features, encoder and decoder | PCM arrives in arbitrary sizes. Encoder and decoder need ordered chunks with distinct state. The encoder can start the next chunk before the previous decoder result. |
| Cohere separates encoder and decoder | Whole clips favor length grouping. A live decoder must admit new clips as sequences finish. |
| Cohere keeps prefill and token generation in one decoder | Both phases share one slot, source projections and text history. Splitting would require a new ownership and transfer protocol. |

Use an internal graph call for dependent work that shares one scheduling
decision. Give independent batching to the stage scheduler. Avoid a second
request queue in the runner that bypasses cancellation, fairness or metrics.
If proposing a new boundary, measure queue delay, payload bytes, device
copies and overlap under the same end-to-end workload.

## Choose a scheduler by input and completion

| Work contract | Base class | Example |
| --- | --- | --- |
| Consume a closed input in one scheduled step | `SimpleScheduler` | Zipformer encoder and decoder |
| Accept client input over time and retain state | `SessionScheduler` | Nemotron features |
| Consume incremental output from an upstream stage | `StreamingSimpleScheduler` | Nemotron encoder and decoder |
| Convert tokens to audio with a distinct first chunk | `StreamingVocoderScheduler` | CosyVoice3 vocoder design |
| Admit a prompt or source and generate successive tokens | `OmniScheduler` | Cohere decoder draft |

A streaming flush may use the Decode phase without generating tokens.
An offline upload may drive an autoregressive decoder. Choose independently
for every stage. See [selection and commit](scheduler.md#selection-and-commit).

## Inheritance and reuse

- Give every stage a concrete `<Model><Stage><Core>` scheduler, even with no
  overrides. Its runner is `<Model><Stage>ModelRunner`. Only override hooks
  that express the model's policy. Keep selection and accounting in the core.
- Share model-local behavior through an intermediate subclass where useful.
  Nemotron's encoder and decoder both inherit chunk readiness from
  `NemotronChunkStreamingSimpleScheduler` and retain distinct names.
- Keep models independent. Zipformer and Cohere can share the calculation
  for length ordering and padded cost without inheriting each other's
  encoder classes. Keep the maximum length and invalid-input rules local.
- Put a network block shared by two models in `src/layers/`. Propose common
  scheduling helpers in a separate shared-runtime PR. Explain which existing
  hooks cannot express the change and cover every affected model.
- Use `Model::capabilities()` for endpoint eligibility. A model must process
  incoming audio before commit to advertise realtime transcription.

## State, units and backpressure

The scheduler decides **who runs**. The runner decides **how the selected
items execute**. The graph runner manages computation buffers.

| Owner | Required invariant |
| --- | --- |
| Scheduler | Use resolved `stage.params`. Bound live slots, items per batch and work per step separately. Preserve progress for older requests. |
| Stage | Route data and completion by request ID. Preserve order within each stream. |
| Model runner | Use the slot and owner ID for state. Reset on reuse. Return results with the correct IDs after regrouping. |
| Graph runner | Keep compatible graph allocations reusable. Invalidate references when the key's generation changes. |
| Model | Define legal positions, masking, overlap, history bounds, stopping and final flush. |

A stage taking 80-float mel frames must request 320 feature units for four
frames. Count only valid source frames in a mask. Charge padding when the
graph actually processes it. For an indivisible prefill, review the remaining
budget after decode. Returning the full pending count from `prefill_units`
alone cannot prevent the core from clamping it.

Before increasing slots, estimate per-slot state, model weights, graph
workspaces and queued payloads separately. A waiting request may still hold
large input buffers. Keep persistent tensors inside their owning runner.
Send only the next stage's inputs. Check the cost of device-to-host and
host-to-device copies even when CPU vectors move without copying.


## Add a model

Use a stable architecture name consistent with the model family. For example,
`nemotron_3_5_asr_streaming` is the folder and namespace suffix, while
`nemotron-3.5-asr-streaming` is the architecture ID.

1. Create `src/models/<name>/` with a private header for parameters and
   network classes. Keep one source file per network. Place stage schedulers,
   runners, metadata parsing and `load_<name>()` in `<name>.cpp`.
2. Implement checkpoint matching and variant checks. Map metadata with
   `Key{"gguf.key", "config.json.path"}`. Apply format-specific aliases
   before declaring tensors. Follow the [loader contract](model-loader.md).
3. Define stages in `pipeline_config()`. Set the stage name, successor,
   scheduler kind and limits. Enable upload splitting with model-specific
   limits for whole clips that have a maximum length.
4. Wire `capabilities()`, `create_scheduler(stage)` and
   `create_model_runner(stage)`. Handle every declared stage and reject
   unknown names. Validate [runner state](model-runner.md) separately
   from [graph lifetime](graph-runner.md).
5. Register the loader in `src/models/registry.cpp` and sources in
   `src/CMakeLists.txt`. Add a synthetic checkpoint in `tests/test_models.cpp`
   and gate real-checkpoint tests on the relevant environment variables.

## Customize a scheduler

The model selects the core with `SchedulerKind` and supplies the subclass
through its factory. For example, the Zipformer decoder uses the default policy
with a model-specific identity.

```cpp
class ZipformerOfflineDecoderSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override {
        return "zipformer_offline_decoder_simple_scheduler";
    }
};
```

1. In the model's `.cpp`, derive from the core scheduler of the stage's `SchedulerKind`
   (`<vwedjat/schedulers.hpp>`) and name it `<Model><Stage><Core>`, with `name()` the
   same in snake case: `ZipformerOfflineEncoderSimpleScheduler`,
   `zipformer_offline_encoder_simple_scheduler`. Override the hooks that differ (see the
   [hook table](scheduler.md#inheritance)), or none. `select()` is final: the steps stay, the hooks change.
   `Request::ready_since` says how long a request has waited; `hold()` returns how long
   to wait for more input.
2. Return it from `Model::create_scheduler(stage)` for its stage. `stage_scheduler()`
   refuses (`std::logic_error`) a stage without one, one that does not derive from the
   stage's core scheduler, one whose name does not end in `_<stage>_<core>`, and one not
   built from `stage.params` (the runner sizes its states by them).
3. Test it with explicit times (`next_batch(batch, &wait, now)`) in
   `tests/test_models.cpp`, and check its name there.

See [stage validation](../src/scheduling/scheduler.cpp) for the exact checks.

When a model needs a hook the core schedulers do not have, or a scheduler useful to
several models, change `src/scheduling/` in a pull request of its own, with tests for
every model it affects: a new core scheduler is a `SchedulerKind` value, a class in
`schedulers.hpp` and `src/scheduling/`, and a case in `make_scheduler()`. Code owners
review it (`.github/CODEOWNERS`).

## Review before merging

- [ ] Inspect the checkpoint with and without weights. Reject unsupported
  variants, malformed shapes and surplus tensors. Record the supported formats.
- [ ] Test stage order, endpoint capabilities, concrete scheduler names, core
  inheritance, resolved limits and task-wide overrides.
- [ ] Exercise one request, mixed lengths, exact budget, an overlong request,
  sparse slots, admission under load, cancellation and slot reuse after failure.
- [ ] For streaming, test fragmented input, multiple pending chunks, final
  partial input and exactly one flush. For generation, test prompt positions,
  mixed prefill and decode, EOS and maximum length.
- [ ] Compare reference tokens on identical input and GGUF, with stated
  tolerances for intermediate tensors. Record revision, input, commands and
  skipped device or checkpoint checks.
- [ ] For performance claims, compare full requests on the same hardware.
  Report latency, throughput, quality, failures and memory. Check audio backlog
  for live streams. Use [metrics](metrics.md) to explain the bottleneck.
- [ ] Update the affected component docs. Keep experiments and release
  procedures outside the runtime specification.

Build, test and benchmark commands live in [Contributing](../CONTRIBUTING.md).
