# Metrics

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
| `vwedjat_audio_input_seconds_total`, `vwedjat_audio_output_seconds_total`, `vwedjat_text_{input,output}_bytes_total` | counter | Received and produced; received audio is not processed audio |
| `vwedjat_audio_processed_seconds_total` | counter | Input audio through the whole pipeline; its rate is the ASR throughput in x real time |
| `vwedjat_audio_dropped_seconds_total` | counter | Input audio of requests that failed or were aborted before it was processed |
| `vwedjat_audio_backlog_seconds` | gauge | Input audio received and not through the pipeline yet: received = processed + dropped + backlog |
| `vwedjat_stage_batch_latency_seconds`, `vwedjat_stage_batch_size` | histogram | One `run_batch` of a stage |
| `vwedjat_stage_busy_seconds_total` | counter | Time in `run_batch`; its rate is the stage's busy fraction |
| `vwedjat_stage_running_reqs`, `vwedjat_stage_queue_reqs`, `vwedjat_stage_max_slots` | gauge | Requests holding / waiting for a slot |
| `vwedjat_model_span_seconds` | histogram | A step of the model code (`span` label), timed with `metrics::Span` |
| `vwedjat_engine_load_weights_time` | gauge | Seconds to load the checkpoint |

Audio counts as processed when the terminal stage says so: a runner sets
`ModelRunnerOutput::audio_done` to the samples of the request that are through the whole
pipeline once that output is out (Nemotron's decoder: those behind the encoder chunks it
has decoded, each sample once whatever the chunks' overlap and padding). The Coordinator
keeps the largest, never more than it received, and counts the rest of a request when it
completes, so a model that says nothing is counted at the end of each request. A client
that asks for it (`OmniRequest::report_progress`; `/v1/realtime?progress=true` sends it
on as `vwedjat.input_audio.processed` events) also gets an item each time a request
moves on, text or not.

Model code times its steps with a span; it lands in `vwedjat_model_span_seconds` and in
the trace:

```cpp
#include <vwedjat/metrics.hpp>

void Encoder::forward(...) {
    metrics::Span span("encoder");
    ...
}
```

## Interpreting stage load

A stage queue counts requests waiting for slots. An active stream can have
several chunks pending while the queue is empty. Use audio backlog and
per-request progress to detect that case. Batch size measures scheduler
items before the runner groups or pads them. Stage busy time includes host
work and waits inside a batch. GPU utilization needs a device measurement.

[Metric implementation](../src/core/metrics.cpp) · [Stage instrumentation](../src/pipeline/stage.cpp)
