# Stage

A [Stage](../src/pipeline/stage.cpp) owns one event loop, inbox, waiting queue,
[scheduler](scheduler.md) and [model runner](model-runner.md). Incoming
messages are handled on the stage thread. Other stages can make progress on
different batches concurrently. Separate threads alone do not guarantee
concurrent GPU execution.

## One iteration

1. Drain the inbox. An idle stage blocks until input arrives or a scheduling
   delay expires. Handle new input, stream completion and aborts.
2. Admit waiting requests into available slots. Keep pending input associated
   with its request.
3. Ask the scheduler for a batch. Take each item's selected input units.
   A Decode item gets an empty payload.
4. Run the model. Route output and progress by request ID, mark finished
   items and commit the scheduler step. On an exception, fail the batch.
5. Retire completed requests, propagate completion, admit waiting work again
   and update queue and running gauges.

A cancelled ID is remembered for a bounded period to discard late messages.
Queued requests can be removed before they ever acquire a slot. Cancellation
of an active request must reach retirement before another owner uses its slot.

## StagePayload

A [payload](../include/vwedjat/proto.hpp) normally carries one of PCM samples,
token IDs, text bytes or feature floats. A feature frame may contain many
floats. A scheduler that selects a frame must convert that count to the
payload's actual units. A partial text operation must respect UTF-8 boundaries.

[Payload operations](../src/pipeline/stage_payload.cpp) move a complete buffer
when taking all pending input or appending into an empty payload. Appending to
existing data or taking a prefix can copy elements. Moving a host vector does
not eliminate device transfers. Include those transfers when deciding whether
to [split a stage](model-integration.md#choose-stage-boundaries).
