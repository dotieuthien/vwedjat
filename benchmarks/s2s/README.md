# Speech-to-speech serving benchmark

Use this client with a **continuous audio** model such as Moshi. It expects the
server to return PCM even when the agent is silent. A model that stops producing
samples while listening needs a different playback policy. The client measures
delivery, not what the agent says.

It cannot measure the vwedjat C++ server yet. That server has the conversation
endpoint, but no S2S model, and it does not send the `sglang.*` receipts and
`session.closed` that this client waits for.

## Try it without a model

From the repository root, install the benchmark dependencies and run the synthetic
server on loopback.

```sh
uv venv
uv pip install -r benchmarks/requirements.txt
source .venv/bin/activate
python -m benchmarks.s2s.mock_server --port 8000 --max-sessions 2
```

In another terminal, run a short call and upload two lengths of WAV. Neither
command needs a dataset download.

```sh
source .venv/bin/activate
python -m benchmarks --task s2s --model mock --base-url http://127.0.0.1:8000 \
  --mode realtime --scenario tone --concurrency 1,2 --warmup 1 --duration 2 --repeats 1 --record-events
python -m benchmarks --task s2s --model mock --base-url http://127.0.0.1:8000 \
  --mode burst --scenario silence --lengths 1,2 --concurrency 1,2 --repeats 1
```

Try `--concurrency 1,3` to exercise rejection and refinement. An attempted level that
fails or is invalid gives exit code 1, even when lower levels pass. The mock sends
silent PCM, marks the run synthetic and reports simulated unit timing. Its CCU
only tests the client. To reproduce faults, restart it with one of these options.

| Mock options | Effect |
| --- | --- |
| `--processing-ms 100` | A queue builds up at 80 ms per input unit |
| `--startup-ms 500` | Delay the start of processing |
| `--jitter-ms 40 --seed 42` | Vary processing time |
| `--stall-ms 500 --fault-unit 16` | Pause at unit 16, counting from zero |
| `--slow-first` | Delay the first call in a group |
| `--disconnect --fault-unit 16` | Close early |
| `--group 2` | Send two output frames per message |

## Compare servers

The client targets the native [SGLang-Omni protocol](https://github.com/sgl-project/sglang-omni/tree/280eea0750ffb8f610dcb33c82cc0bb4770ecf5a/sglang_omni/serve/realtime).
The reduced fixture in `benchmarks/test_s2s.py` covers receipts and PCM deltas.
For a deployment, verify one session and one offline recording before starting
a sweep. Use the same audio, seed, profile, limits, hardware and client placement.
Record the server revision and launch flags alongside the results.

### Realtime

Launch the session variant of SGLang-Omni with sufficient admission slots.
Choose a session limit that fits your GPU. A limit reached at admission
measures that configuration, even if compute is idle.

```sh
sgl-omni serve --model-path kyutai/moshiko-pytorch-bf16 \
  --variant session --enable-realtime --max_sessions 32 --port 8000
```

From the client terminal, after the server is ready, run

```sh
python -m benchmarks --task s2s --base-url http://127.0.0.1:8000 \
  --model kyutai/moshiko-pytorch-bf16 --s2s-profile moshi --mode realtime \
  --concurrency 1,2,4,8,16,32 --chunk-ms 80 --warmup 30 --duration 180 --repeats 3 --refine 3
```

The client checks `GET /v1/realtime/capabilities` before opening a WebSocket per
call at `/v1/realtime`. After configuration it sends numbered base64 PCM16
appends while reading audio independently. All handshakes must succeed. A failed
setup aborts the level and counts the other calls as aborted. Audio starts
together by default. Use `--stagger 5` to spread starts over five seconds before
the common warm-up. The clock advances at 1× even if a send runs late. Input end,
drain and session close must complete. Late output during drain never improves
playback or throughput.

Moshi uses 24 kHz mono audio and 80 ms units. The first unit has no audio.
For other continuous models use `--s2s-profile continuous` to read input rate,
output rate and unit duration from capabilities. Specify `--initial-units` for
leading units without output. Explicit `--input-rate`, `--output-rate` and
`--frame-ms` must agree with the server. Packet size and model unit are independent.

### Offline

Stop the session server and launch the default pipeline separately.

```sh
sgl-omni serve --model-path kyutai/moshiko-pytorch-bf16 --port 8000
```

In the client terminal, run

```sh
python -m benchmarks --task s2s --mode burst --base-url http://127.0.0.1:8000 \
  --lengths 10,30,60,180 --concurrency 1,2,4,8,16,32 --repeats 3
```

Each `POST /v1/chat/completions` includes one WAV data URI in `audios` and asks
for text and audio. The client decodes `choices[0].message.audio.data` as a WAV.
Moshi output is expected to be 160 ms shorter than the recording, with one frame
of tolerance. The continuous profile defaults to zero offset. Use
`--offline-offset-ms` to change it. Set both rates explicitly for offline models
other than 24 kHz. Whole WAV replies have no observable time to first audio.

Burst starts N uploads together per repeat. Closed keeps N workers sending for
`--duration` seconds and waits for outstanding requests. A failed worker stops.
Both send one warm-up batch per length and load unless `--warmup 0` is set.
RTF is request wall time divided by input duration. RTFx is successful audio
seconds per wall second. Estimated FPS divides output RTFx by frame duration.

### Inputs and results

Speech uses 100 clips from LibriSpeech test-clean by default. Use `--max-samples` to limit
preparation, `--dataset pipecat-stt` for shorter clips or `--wav caller.wav`
for a local recording. The client converts to mono and resamples before timing.
Calls use seeded offsets and wrap the source to the requested length.
`--scenario mixed` alternates one second of speech and silence.

See `python -m benchmarks --task s2s --help` for thresholds. The client writes
`results.json`, `requests.jsonl`, `summary.csv` and `report.md` under
`bench-results/<model>/s2s-<mode>-<time>` or `--out`. Add `--record-events` for
realtime `events.jsonl` with per-call relative timestamps and sample counts.
Use a fresh output directory per run. Audio payloads are not logged.

* TTFA starts at the caller audio clock and includes startup. Receipt lag runs
  from sending the packet completing a unit to receiving `sglang.unit.done`.
  A receipt can precede audio. Without explicit processing timing, server
  processing stays unverified. Only the mock supplies that timing in this version.
* Virtual playback starts at `--playback-ms 160` of buffered PCM. The simulator
  consumes samples at the output rate and resumes immediately after a stall.
  Misses count incomplete frames at fixed playback deadlines. Underrun ratio
  measures the fraction of active playback time without samples. Lag tracks
  expected audio minus received duration at frame intervals. Compare individual
  calls, especially the slowest. Use a warm-up long enough to fill the buffer.
* Each call needs at least 99% output fulfillment, under 1% missed deadlines,
  under 1% underrun and no sustained lag growth. Each run needs 99% success and
  zero rejection. Client overload makes a run INVALID. The sweep stops at the
  first failing or invalid load and refines between passing and failing levels.
  All repeats must pass. Without a failing level, capacity is a lower bound.
  Processing verification additionally requires timing for every measured unit,
  P95 at most 65 ms, P99 at most 80 ms and under 1% over the frame budget.
* Optional `psutil` with `--server-pid` samples the local server process tree.
  Optional `nvidia-ml-py` samples the client host's GPU 0 across all processes.
  Missing samples remain unknown. A rising VRAM trend is a warning.

Run the CPU regression suite from the repository root with
`python -m unittest discover -s benchmarks -t .`.

## Compare native session timing with SGLang-Omni

Realtime runs score the same events twice. Use the **reference** section to
compare native duplex timing with SGLang-Omni. The top-level playback fields
describe vwedjat's continuous-call SLA. They still determine client capacity.
The reference scorer covers the whole call, including warm-up and drain, while
the continuous playback checks cover the measurement window.

| Reference field | Definition |
| --- | --- |
| `unit_lag_s` | Receipt time of `sglang.unit.done` minus the time the last packet covering its media interval finished sending. A short final unit also waits for input end. |
| `unit_miss_rate` | Missing units plus units whose lag exceeds the unit duration, divided by all expected units, including the padded tail. Failed calls contribute all planned units as misses. |
| `first_audio_latency_s` | Time from readiness of the unit carrying the first audio chunk to the first nonzero sample on an unbuffered player. Silent replies have no value. Session `ttfa_s` still measures the first received PCM, including silence, from the caller's start. |
| `startup_buffer_needed_s` | Minimum delay after the first chunk that prevents any gap in the reply. |
| `underrun_s` | Sum of gaps when each reply starts a fixed time after its first chunk. Set `--playback-reserve-ms` (default 80, zero allowed). The separate `--playback-ms` controls how much PCM the continuous player collects before starting. |
| `real_time_factor` | Per reply, elapsed time between first and last chunk divided by the duration before the last chunk. A single chunk and the native run aggregate have no RTF. |

The run's `reference` object in `results.json` pools unit and reply samples at
P50, P90, P99 and max. Read individual replies in `requests.jsonl` and columns
prefixed `reference_` in `summary.csv`. Missing media timestamps or reply
identifiers leave the reference score unavailable with `reference_error` on
the affected request. Receipt timing includes network delay and cannot verify
GPU execution time. Identical scorer output does not establish identical load
generation, admission handling or capacity.

For a reproducible CPU comparison, use a local upstream checkout at
`280eea0750ffb8f610dcb33c82cc0bb4770ecf5a`. In the benchmark environment run

```sh
uv pip install pydantic websockets
SGLANG_OMNI_SOURCE=/path/to/sglang-omni python -m unittest benchmarks.test_s2s_reference
```

The optional test calls upstream `benchmarks.duplex.serving.score_session`
in a separate process. It supplies the Moshi profile (24 kHz PCM16, 80 ms units)
and corresponding input byte rate in memory. Both scorers receive the same
synthetic events. The comparison checks every returned session and reply field
for steady audio, a stall, silence, leading zeros, a padded tail, two replies
and a missing receipt. Without the checkout the local fixture tests still run.
