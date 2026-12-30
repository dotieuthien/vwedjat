# vwedjat system design

vwedjat runs a pipeline per loaded model. Each stage owns a scheduler and a
runner. Stages exchange request data in one process. The model defines what
a step consumes, what it produces and which state survives until the next step.

**Adding a model?** Start with [Model integration](model-integration.md).
It defines the stage boundaries, scheduler inheritance, state ownership and
tests expected of every implementation.

## Follow a request

```text
HTTP or WebSocket ──► Server ──┐
                              ▼
Embedded application ─────► Client ◄───────────────┐
                              │                    │
                              ▼                    │ results
                          Coordinator ─────────────┘
                              │                    ▲
                              ▼                    │
                       Stage A ── payload ──► Stage B
                        thread                thread
                        scheduler             scheduler
                        model runner          model runner
```

The diagram uses two stages for clarity. The [ASR pipelines](asr-pipelines.md)
show why Zipformer uses two and Nemotron uses three.

| Component | Design question |
| --- | --- |
| [Model loader](model-loader.md) | How does a checkpoint become validated weights and model configuration? |
| [Serving](serving.md) | Which model can handle a request and when can it enter the engine? |
| [Pipeline](pipeline.md) | Who owns a request from submission through completion or cancellation? |
| [Stage](stage.md) | How do threads exchange work and avoid holding a slot after completion? |
| [Scheduler](scheduler.md) | Which requests are ready and how much work can they do together? |
| [Model runner](model-runner.md) | Who executes a batch and keeps state between batches? |
| [Graph runner](graph-runner.md) | Which graph allocations can be reused safely? |
| [Attention state](kv-cache.md) | Which keys and values survive a step and who may read them? |
| [Metrics](metrics.md) | What do latency, queue size and audio progress measure? |

## Where design decisions belong

A model controls its own stage topology, tensor operations and scheduling hooks.
The shared runtime owns routing, request accounting and thread lifetime. Changes
to a shared contract require a separate review covering existing consumers.
Document implemented behavior in the component that owns it. Label code under
development explicitly.

[Contributor workflow](../CONTRIBUTING.md)
