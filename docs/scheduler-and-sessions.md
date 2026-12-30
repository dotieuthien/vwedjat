# Stage schedulers and sessions

**Design proposal.** [How it works](development.md#how-it-works) describes the
current runtime. Today, `Client::open_session` submits a request with its input
open. The realtime endpoint closes that request on the first audio commit and
then closes the WebSocket. Supporting a second turn requires a session identity
that survives completion of the first request.

## Design decisions

Each model chooses **one scheduler per stage**. A file upload and a live
microphone can share the same stage, runner and weights. The endpoint determines
how input arrives and how output is delivered. The scheduler decides which work
can run together. The model determines which inference paths it supports.

Session state is available to every stage. A voice assistant, for example, can
use a session scheduler for perception and an autoregressive scheduler for
generation while both refer to the same conversation.

| Component | Responsibility |
| --- | --- |
| Endpoint | Validate model capabilities, decode audio, translate HTTP, SSE and WebSocket events |
| Client | Expose whole requests and session operations to both the server and embedded callers |
| Coordinator | Assign request and session IDs, admit sessions, order operations, route results and coordinate cleanup |
| Stage | Own the inbox, event loop, scheduler and runner. Bind session state to local handles on the stage thread |
| Scheduler | Select ready work, enforce batch limits and track in-flight work |
| ModelRunner | Execute graphs, manage caches and reset or retain state at turn boundaries |
| Model | Declare capabilities, stage configuration, runners and any custom scheduling rules |

## Choosing a scheduler

```text
Scheduler
├── SimpleScheduler
├── StreamingSimpleScheduler
│   └── StreamingVocoderScheduler
├── SessionScheduler
└── OmniScheduler
```

| Scheduler | When to run | Example stage |
| --- | --- | --- |
| Simple | Once the entire input is available, oldest ready first. The Zipformer offline encoder groups the rest by similar length | Zipformer offline encoder and decoder, CosyVoice3 preprocessing |
| StreamingSimple | As an upstream stage produces usable input within a request | Incremental processing between stages |
| StreamingVocoder | As speech tokens accumulate, with a smaller first chunk | CosyVoice3 vocoder |
| Session | When a whole request or the next ordered operation of a session is ready | Nemotron and Zipformer streaming ASR |
| Omni | Decode active sequences first, then spend remaining capacity on prefill | CosyVoice3 TTS engine |

The design follows sglang-omni's separation of session and request lifetimes.
In vwedjat, `Stage` already owns the event loop and `Scheduler` owns request
bookkeeping. Making `SessionScheduler` a direct subclass of `Scheduler` lets it
select work across uploads and open sessions without inheriting the whole-input
requirement of `SimpleScheduler`.

Use the stage's default scheduler unless the model needs different behavior.
For example, the Zipformer offline encoder can override `fits` to charge the
longest input length times the batch size. Its decoder can use the default
`SimpleScheduler`. Scheduler names are diagnostic labels. Dispatch uses the
stage configuration.

Share round-robin selection between streaming and session schedulers. Keep
fixed chunk sizes, equal-length batching and lookahead flushing in reusable
ASR helpers. A model can override readiness, step size and batch compatibility
without reimplementing request bookkeeping.

## Endpoint behavior

Models declare capabilities such as `transcription`, `realtime` and `speech`.
A model with preprocessing before a streaming encoder can still serve realtime
audio. When a client explicitly names a loaded model that lacks the requested
capability, return an error. When it omits the name, choose a compatible default.

| Endpoint | Input | Output | Runtime work |
| --- | --- | --- | --- |
| POST `/v1/audio/transcriptions` | Complete file | Final transcript | Submit a closed request |
| Same endpoint with form field `stream=true` | Complete file | SSE deltas and final transcript | Same submission, stream available results |
| WebSocket `/v1/realtime` | Audio appended over time | Partial and final results per turn | Open a session, append, commit turns, close |
| POST `/v1/audio/speech` | Text | Audio, complete, streamed or as SSE | Submit to the TTS pipeline |

Long uploads may still be split into independent requests according to
`PipelineConfig::audio_chunking`. That split is separate from the internal
encoder chunks of a streaming model. SSE cannot guarantee an early partial
result when the model only emits text at completion.

## Session lifetime

A session owns an ID, metadata and bindings to stateful stages. Each turn has
its own request ID for output, cancellation and completion. A standalone file
request has no session ID. The operation names below describe proposed behavior.

```text
open S
  append S, A       → start request A and accept audio
  append S, A       → reuse A's encoder state
  commit_turn S, A  → drain remaining audio, flush and complete A
  append S, B       → start request B on the same session
  commit_turn S, B  → flush and complete B
close S             → release remaining stage bindings
```

- **Open** reserves session capacity. If a stage cannot bind state, unwind any
  bindings already acquired and return the capacity.
- **Append** preserves arrival order within a session. Only one operation that
  mutates a given stage's session state may run at a time. Independent sessions
  can share a batch.
- **Commit turn** seals that turn's input. Queue later turns behind the flush.
  Emit one terminal result and release request resources. Reset ASR state for
  independent utterances. A conversational model may retain dialogue history.
  This operation is distinct from `Scheduler::commit`, which accounts for a
  completed batch.
- **Control** can update supported metadata or interrupt a turn. Apply updates
  at a defined boundary, such as the next turn. On interruption, drop queued
  work for the cancelled turn and suppress late output.
- **Close** stops new input and releases session resources once. On disconnect,
  cancel unfinished work. Wait for in-flight graph execution to finish before
  recycling a slot. A repeated close must never free another session's state.

Keep single-turn clients working by allowing the existing close operation to
finish an open turn before releasing the session. A realtime audio commit uses
the turn operation so the connection remains available.

## Sharing compute between uploads and live audio

A Nemotron stage can receive a closed file request and live audio concurrently.
The model may process both with its streaming graph. A dedicated offline graph
is optional. The scheduler considers the next eligible step of each request,
skips sessions waiting for audio and batches compatible steps within the
sequence and work budgets. Check graph, shape and cache compatibility before
mixing work. A flush may need a separate batch.

Round-robin selection among ready requests gives admitted uploads and live
streams opportunities to run. It cannot free slots held by idle sessions.
Bound open sessions separately from in-flight batches and account for retained
cache memory. Measure live latency and upload progress under mixed load before
choosing reserved capacity or priority rules.

## Delivery and verification

1. **Stage schedulers.** Replace batch policies with scheduler subclasses and
   shared selection helpers. Test default selection, padded batches, chunk
   readiness, flush and cancellation. Preserve single-turn model output.
2. **Session runtime.** Add independent identities, ordered operations and
   stage bindings. Test two turns on one session, interleaved sessions, failed
   open, cancellation during execution, repeated close and safe slot reuse.
3. **Realtime API.** Validate capabilities and map commit, update, clear and
   disconnect to runtime operations. Test an explicitly selected offline model,
   two turns on one socket, concurrent uploads and live audio, and equivalent
   final transcripts for streamed and buffered responses to the same upload.
