# Adding a model to vwedjat

## Plan the first working request

Read the [model contract](../../../../docs/model-integration.md) and inspect the target branch.
Record the checkpoint, supported variants, upstream revision, sample input and expected
output. Trace one request from the client through each stage to completion. Identify
what the current runtime already provides before proposing an extension.

- Pick the task for engine limits. List the operations the model can actually serve.
  Check [model.hpp](../../../../include/vwedjat/model.hpp) on the target branch.
  Where named capabilities exist, use them. For example, Nemotron declares
  `{Capability::Transcription, Capability::RealtimeTranscription}`. Preserve the
  existing wire names when changing C++ declarations.
- Check file input, streaming output and live input separately. Verify a supported
  request and an unsupported one through the server. For a new parameter, follow
  its value from request parsing to inference and test that it takes effect.
- Fill in the stage table from the model contract. Choose an existing scheduler
  for each stage by [readiness and completion](schedulers.md). Explain any new
  hook with a workload the current hooks cannot express.

## Split work at review boundaries

A model PR must leave `include/vwedjat/`, `src/core/`, `src/scheduling/` and `src/pipeline/` unchanged.
Use model-local hooks first. If they cannot express the requirement, explain why in a
separate core PR with regression tests. Link that PR from the model PR and check the
model diff against its intended base before review.

| Change | Where it belongs | Evidence for review |
| --- | --- | --- |
| Checkpoint, graph, model state, scheduler policy | Model implementation and registration | Load and reject fixtures, reference parity, batch independence |
| New task, shared scheduler hook or cache contract | Separate runtime PR when needed | Consumer, existing limitation, tests for affected models and unchanged defaults |
| New endpoint or session protocol | Serving layer | Routing, validation, disconnect and error tests |
| Performance tuning | After a correct baseline | Comparable full requests and a profile explaining the gain |

Reuse existing endpoints and core types when they fit. A model using existing ASR
routes can ship in one model PR. For a new task such as S2S, distinguish support
for engine flags from a working conversation handler. State dependencies and
unfinished paths in the PR so a partial port cannot be mistaken for a working model.

## Verify the port before tuning

1. Follow the [loader contract](../../../../docs/model-loader.md). Start with one
   supported checkpoint and a reference request. Compare intermediate outputs and
   final tokens or audio using explicit tolerances appropriate to the model.
2. Trace ownership of persistent state. Reuse [KVCachePool](../../../../docs/kv-cache.md)
   for compatible attention state. Check position, reset, cancellation and slot reuse.
   Verify standalone and batched results, including a short request beside a long one.
3. Inspect [graph execution](../../../../docs/graph-runner.md). Record device, dtype,
   size and lifetime at each stage boundary. Moving a host vector can still leave
   device transfers on both sides. Check actual backend dispatch and CPU fallback.
4. Establish full-request performance with one engine instance at a time. Use the
   workload the model serves. Compare candidate and baseline with matching hardware,
   precision, inputs and decoding settings. Use traces to explain time spent in
   queues, copies, synchronization or kernels before changing stage boundaries or
   adding fusion. Check quality and supported device paths again after tuning.
5. Run the [pre-merge checklist](../../../../docs/model-integration.md#review-before-merging).
   Report exact commands, what passed, what was skipped and which operations users
   can run. Update user-facing examples only for working paths.
