# Scheduler

Each stage owns a scheduler. The base class tracks requests, slots and
completion. The model chooses the core policy through `StageConfig::scheduler`
and supplies a [concrete subclass](model-integration.md#customize-a-scheduler).
The coordinator routes requests. Only the stage selects a batch.

## Inheritance

```
Scheduler                      request lifecycle (abstract)
  SimpleScheduler              whole requests
  SessionScheduler             whole requests, and sessions: input over time, state kept
  StreamingSimpleScheduler     input streamed by the stage before
    StreamingVocoderScheduler  tokens -> audio, small first chunk
  OmniScheduler                autoregressive: decode first, then prefill
```

Session and streaming schedulers share round-robin selection. The session
scheduler accepts client input directly. The streaming scheduler consumes
incremental output from an upstream stage.

| `SchedulerKind` | Core | Used for | What it picks | Hooks |
|---|---|---|---|---|
| `Simple` | `SimpleScheduler` | Preprocessing, one-shot encoders | Oldest ready request first, then FIFO by default until one does not fit. Zipformer offline orders the rest by distance from the first clip’s length. | `is_ready`, `order_tail`, `fits`, `hold` |
| `Session` | `SessionScheduler` | Live input (a microphone) and uploads in one stage: streaming ASR | Every ready request once a step with what it has, longest wait first; one that does not fit waits | as `StreamingSimple`; `decodes` for a flush |
| `StreamingSimple` | `StreamingSimpleScheduler` | A stage fed chunk by chunk by the stage before, within one request | All the pending input of each ready request, longest wait first | `is_ready`, `step_units`, `before`, `fits`, `hold`, `plan` |
| `StreamingVocoder` | `StreamingVocoderScheduler` | Tokens → audio | A small first chunk for low latency, bigger chunks after; new requests first | as `StreamingSimple`, `chunk_of` |
| `Omni` | `OmniScheduler` | Autoregressive generation | One decode token per request first, then chunked prefill with the remaining budget | `prefill_units` |

## Work limits

| Setting | Scope |
| --- | --- |
| `max_slots` | Requests holding live state in this stage |
| `max_batch_size` | Selected items in one call to the runner |
| `max_batch_units` | Work budget interpreted by the stage policy |
| `chunk`, `first_chunk`, `prefill_chunk` | Step sizes used by the applicable scheduler |

[Engine arguments](../src/pipeline/engine_args.cpp) resolve model defaults
before constructing the scheduler and runner. The ASR overrides
`--asr.engine.max_slots` and `--asr.engine.max_batch_size` apply to every ASR
stage. TTS uses the corresponding `--tts.engine.*` flags. Both the scheduler
and the runner must use the resolved `stage.params`. Server [admission](serving.md)
has separate limits.

For a streaming step, `plan` sees eligible requests before individual items
are sized. A runner can regroup or pad the selected rows for graph reuse.
The [batch size metric](metrics.md) counts the original selection.

## Selection and commit

[Scheduler](../src/scheduling/scheduler.cpp) owns request accounting. The
stage admits work into free slots. Each selection describes the request,
slot, phase, position and unit count for every row. The base rejects duplicate
IDs, incorrect phases and consumption beyond pending input. The runner can
signal completion before the stage commits the batch. A cancelled request
also needs retirement before its slot can be reused.

- [Simple](../src/scheduling/simple_scheduler.cpp) admits the first ready item
  even if it alone exceeds the work budget. It stops at the first later item
  that fails `fits`. Validate unsupported individual lengths in the model.
- [Round robin](../src/scheduling/round_robin.hpp) lets streaming and session
  schedulers skip an incompatible item and consider other ready requests.
- [Omni](../src/scheduling/omni_scheduler.cpp) chooses decode items first.
  It clamps each prefill to the remaining budget even when an override returns
  the full input. The model must support splitting or guarantee a whole input
  fits. A permanently full decode batch can delay new prefills.

See [ASR pipelines](asr-pipelines.md) for the concrete policies and
[the extension contract](model-integration.md#customize-a-scheduler) for
subclass validation.
