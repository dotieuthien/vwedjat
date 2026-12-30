# Pipeline and request lifetime

[PipelineRunner](../src/pipeline/runner.cpp) constructs the configured stages,
connects their outputs and controls the stage threads. The [Coordinator](../src/pipeline/coordinator.cpp)
tracks the request across those threads. Each [stage](stage.md) independently
admits and batches its local work.

## Submission and delivery

| Client operation | Effect |
| --- | --- |
| `submit` | Send a complete input to the entry stage |
| `open_session` | Start a request with its input open and return its request ID |
| `append_session` | Append samples under the same ID |
| `close_session` | Seal input so pending work can flush |
| `recv` | Receive output, optional progress and the terminal result |
| `abort` | End the request and propagate cancellation across stages |

For one Nemotron stream, the coordinator submits PCM to features. Features
sends mel frames directly to the encoder inbox. The encoder sends projected
frames to the decoder inbox. The terminal stage returns results to the
coordinator. Intermediate payloads do not need to pass through the client.

The client request ID follows the request. The scheduler's local ID, slot
and batch row can differ in each stage. An upstream stage can retire and
reuse a slot while downstream work is still running. State that must survive
a handoff must be owned by the receiver or transferred with a valid lifetime.

## Completion and failure

A stage forwards available output before signaling end of input downstream.
Closing input allows an ordered flush. Cancellation removes queued work and
invalidates active work. A runner exception fails the selected batch. The
coordinator propagates aborts to the other stages for those requests.
Unrelated requests can continue.

The terminal item carries an error kind for unsuccessful requests, including
`NotImplemented`, `Internal` and `Aborted`. On shutdown the runner stops the
stage threads and fails pending requests. The coordinator accounts for any
unfinished audio in [metrics](metrics.md).

[Client implementation](../src/pipeline/client.cpp) · [Pipeline tests](../tests/test_pipeline.cpp)
