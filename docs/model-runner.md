# Model runner

The stage calls [ModelRunner::run_batch](../include/vwedjat/model_runner.hpp)
with a ScheduleBatch and one input per item in the same order. Each output
carries its request ID. The runner may regroup items internally by graph shape
but must map results back to their owners.

## Identity and lifetime

| Identifier | Validity | Use |
| --- | --- | --- |
| Request ID in the batch | One local request | Associate inputs and results |
| Slot | Until retirement in this stage | Address persistent state |
| Batch row | One call | Pack and unpack graph inputs |
| Position | Within one scheduler phase | Account for consumed work |

A stateful runner checks `SlotRequests::is_new(slot, id)` or initializes state
on an equivalent explicit admission path. A position of zero can also occur
when Decode begins. It is unsafe as a new-request test. Apply the same reset
rules when a long request fails and a short request takes the slot.

## Work and results

A runner can use CPU routines, a [graph runner](graph-runner.md) or several
graph calls. It owns model-specific tensors, masks, [attention history](kv-cache.md)
and predictor state. Allocate slot-indexed structures from resolved stage
parameters. Avoid using the number of rows in a single batch as capacity.

Return available data with the item's ID. Set `finished` when this stage has
completed the request. A terminal ASR runner can report cumulative
`audio_done` in original input samples even when it emitted no text.
The [stage](stage.md) commits work and routes results. A runner that throws
fails the whole selected batch, so isolate unsupported inputs before grouping
them with valid requests.
