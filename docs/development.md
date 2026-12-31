# Development

For contributors: how the runtime works, where the code lives, how to add a model or a
scheduler, and the conventions. Coding agents: see also [AGENTS.md](../AGENTS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/overview-dark.svg">
  <img alt="vwedjat architecture: clients (OpenAI SDK, the web UI, a live microphone) call vwedjat serve; for each model a Coordinator sends requests through its stages, one thread each; in a stage the Scheduler keeps the requests, its subclass picks each batch and the ModelRunner runs it as ggml graphs on CPU, CUDA or Metal; results stream back the same way. Nemotron ASR and CosyVoice3 TTS have three stages." src="images/overview-light.svg">
</picture>

For the proposed stage schedulers and multi-turn session lifecycle, see the
[scheduler and session design](scheduler-and-sessions.md).

## How it works

The runtime follows sglang-omni's roles. sglang-omni runs stages in separate processes
connected by ZMQ. vwedjat runs them in one process, one thread per stage, and a stage
hands its output straight to the next stage's inbox (sglang-omni's same-process path).

```
HTTP threads (serve/openai_api)
   │  Client::submit / open_session / append_session / recv
   ▼
Coordinator ── NewRequest ──► Stage[preprocessing] ──► Stage[tts_engine] ──► Stage[vocoder] ──┐
   ▲                          inbox + thread           inbox + thread        inbox + thread    │
   └──────────────────────────── StreamMessage / CompleteMessage ◄─────────────────────────────┘
```

| vwedjat | sglang-omni | Role |
|---|---|---|
| `PipelineRunner` (`pipeline/runner.cpp`) | `MultiProcessPipelineRunner` | Builds the stages from `PipelineConfig`, starts and stops their threads |
| `Coordinator` (`pipeline/coordinator.cpp`) | `Coordinator` | Request ids and state (pending → running → completed / failed / aborted); sends input to the entry stage; collects `StreamMessage` / `CompleteMessage`; broadcasts aborts |
| `Stage` (`pipeline/stage.cpp`) | `Stage` | Inbox + scheduler + `ModelRunner` + event-loop thread; routes output to the next stage or the Coordinator |
| `Scheduler` (`scheduler.hpp`, `scheduling/scheduler.cpp`) | the base of sglang-omni's schedulers | Request lifecycle, the same for every stage: slots, input received and closed, Prefill → Decode, finish / cancel / commit. Abstract: a subclass picks the batches |
| `SimpleScheduler`, `SessionScheduler`, ... (`schedulers.hpp`, `scheduling/`) | the same names | The core schedulers: which ready requests run together, and how long to wait for more. Each stage of a model runs the model's own subclass of one (`NemotronAsrSessionScheduler`; `NemotronSessionScheduler` in sglang-omni) |
| `ModelRunner` | `ModelRunner` | Model code of one stage: `run_batch(batch, inputs)`; on the entry stage also `admit(slot, params)`, the request's parameters (`language`, `voice`) |
| `Client` (`pipeline/client.cpp`) | `Client` | What the server (or an app) calls: `submit`, `open_session` / `append_session` / `close_session`, `recv`, `abort` |
| `serve/openai_api`, `serve/protocol`, `serve/launcher` | same | HTTP routes, request schemas, server lifecycle |
| `serve/transcription_chunking` | same | Long uploads to `/v1/audio/transcriptions`: split at quiet points into chunks, each a request of its own, texts joined; for models whose `PipelineConfig::audio_chunking` is enabled, with its limits |
| `serve/admission` | `max_running_requests`, `max_queued_requests` | Per model: requests in the pipeline at once, how many more wait in arrival order, HTTP 503 past both |

Each stage thread runs this loop:

```
while (running) {
    messages = inbox.get_all(block = idle)     // sleeps only when there is nothing to do, or as
                                               // long as the scheduler waits for more input
    process_input_requests(messages)           // new requests, input chunks, aborts
    if (scheduler.next_batch(batch)) {         // the stage's scheduler picks the batch
        outputs = model_runner.run_batch(batch, inputs)
        route(outputs)                         // next stage's inbox, or the Coordinator
        scheduler.commit(batch)
    }
}
```

The loop never waits on IO. Other threads only put messages into its inbox, and
routing is a direct put. When there is no work, the thread sleeps on a condition
variable and wakes within microseconds of a new message, so an idle server uses no CPU.

Terms:
- **Request:** one client request. It flows through every stage. Each stage's output is
  a `StagePayload` (PCM, tokens, text, or features: frames a model passes between two of
  its own stages), which becomes the next stage's input.
- **Slot:** a request owns a slot in each stage, which is the index of its state
  (KV cache, conv cache, LSTM state) in the model runner. A runner resets the slot when
  it sees a request id the slot did not hold before (`SlotRequests`). Attention keys and values
  that outlive a step are kept by a `KVCachePool`: [KV cache](kv-cache.md).
- **Units:** what schedulers count. These are PCM samples, tokens or text bytes,
  depending on the stage.
- **Errors:** if a model runner throws, only the requests in that batch fail. The
  Coordinator aborts them in every stage, and the other requests keep running. The
  client's last `StreamItem` carries the message and an `ErrorKind`: `NotImplemented`
  when the runner threw `NotImplemented`, `Internal` for any other exception, `Aborted`
  for an abort. The server answers 501, 500 and 503 for them (`serve/protocol.hpp` lists
  every status and code it answers).

### Schedulers

Each stage has a scheduler. The base class, `Scheduler`, keeps the requests; its
subclasses pick each batch. A model names the core scheduler of each stage
(`StageConfig::scheduler`), and runs its own subclass of it there (see "Customize a
scheduler"). The Coordinator above the stages routes requests and does not batch.

The core schedulers have sglang-omni's names, and the same hierarchy:

```
Scheduler                      request lifecycle (abstract)
  SimpleScheduler              whole requests
  SessionScheduler             whole requests, and sessions: input over time, state kept
  StreamingSimpleScheduler     input streamed by the stage before
    StreamingVocoderScheduler  tokens -> audio, small first chunk
  OmniScheduler                autoregressive: decode first, then prefill
```

In sglang-omni `SessionScheduler` derives from `SimpleScheduler`, which holds the inbox
and the loop; here those are the `Scheduler`'s and the `Stage`'s, so it derives from
`Scheduler` itself.

| `SchedulerKind` | Core | Used for | What it picks | Hooks |
|---|---|---|---|---|
| `Simple` | `SimpleScheduler` | Preprocessing, one-shot encoders | Oldest ready request first, then FIFO by default until one does not fit. Zipformer offline orders the rest by distance from the first clip’s length. | `is_ready`, `order_tail`, `fits`, `hold` |
| `Session` | `SessionScheduler` | Live input (a microphone) and uploads in one stage: streaming ASR | Every ready request once a step with what it has, longest wait first; one that does not fit waits | as `StreamingSimple`; `decodes` for a flush |
| `StreamingSimple` | `StreamingSimpleScheduler` | A stage fed chunk by chunk by the stage before, within one request | All the pending input of each ready request, longest wait first | `is_ready`, `step_units`, `before`, `fits`, `hold`, `plan` |
| `StreamingVocoder` | `StreamingVocoderScheduler` | Tokens → audio | A small first chunk for low latency, bigger chunks after; new requests first | as `StreamingSimple`, `chunk_of` |
| `Omni` | `OmniScheduler` | Autoregressive LLMs | One decode token per request first, then chunked prefill with the remaining budget | `prefill_units` |

None of the core schedulers waits: a batch runs as soon as something is ready.
`plan()` sees a step's ready requests before any is sized, for a scheduler that shares a
step between them. Nemotron's encoder and decoder run one chunk of a stream a step, once it is
complete (`is_ready`, `step_units`), the stream that ran longest ago first.
Streaming ASR that runs a stream in fixed chunks through a cache has those hooks in
`scheduling/chunked_session.hpp` (a full chunk, one a step, only chunks of the same length
in a batch).

A scheduler sees a `Request`, not the runner's state. When the shape of an item depends
on that state, the runner groups the batch itself in `run_batch()` and runs one graph
per group. `vwedjat_stage_batch_size` then counts the scheduler's batch, which can be more
than one graph. Nemotron's runners also round a batch up to one of a few sizes
(`batch_shape()`) and ignore the rows that fill it, so that batches of nearby sizes share a graph.

A model sets each stage's limits in `pipeline_config()` (`SchedulerParams`). The command
line can replace two of them for every stage of the models of a task, as sglang-omni's
`--<stage>.engine.*` does for one stage: `--asr.engine.max_slots`, `--asr.engine.max_batch_size`
(`--tts.engine.*` for TTS, `--s2s.engine.*` for S2S). `resolve_pipeline_config()` applies them (`EngineArgs`) before the
stages, their schedulers and their model runners are built, so a runner that sizes its states
by `stage.params` gets the new values; every entry point (`serve`, `inspect`, `bench`,
`transcribe`) goes through it, and `inspect`, the server log and `/model_info` show the result.
A model must not read limits from anywhere but `stage.params`. The server's admission
(`--max-running-requests`, `--max-queued-requests`) is separate from both.

Use `Task` to select engine limits. Declare each operation the model serves in
`Model::capabilities()`. The server checks `supports(Capability::...)` before routing a request.

| C++ capability | API and CLI name | Operation |
| --- | --- | --- |
| `Transcription` | `transcription` | Upload a recording to `/v1/audio/transcriptions` |
| `RealtimeTranscription` | `realtime` | Transcribe live audio over `/v1/realtime` |
| `Speech` | `speech` | Synthesize audio at `/v1/audio/speech` |
| `RealtimeConversation` | `conversation` | Full-duplex audio session (handler pending) |

Nemotron declares both `{Capability::Transcription, Capability::RealtimeTranscription}`.
Zipformer and Cohere wait for a whole utterance and declare only `{Capability::Transcription}`.
Streaming the response to a file upload still uses `Transcription`.

### Models

| Model | Pipeline | Network files |
|---|---|---|
| Nemotron 3.5 ASR Streaming 0.6B (`nemotron-3.5-asr-streaming`) | `features` [session] → `encoder` [streaming_simple] → `decoder` [streaming_simple] | `features.cpp`, `encoder.cpp`, `decoder.cpp` |
| Cohere Transcribe 2.0 (`cohere-transcribe-2`) | `encoder` [simple] → `decoder` [omni] | `fbank.cpp`, `encoder.cpp`, `decoder.cpp`, `slots.cpp` |
| Fun-CosyVoice3 0.5B (`cosyvoice-3-tts-streaming`) | `preprocessing` [simple] → `tts_engine` [omni] → `vocoder` [streaming_vocoder] | `frontend.cpp`, `llm.cpp`, `flow.cpp`, `hift.cpp` |
| NemotronLabs VoiceChat 11B (`nemotronlabs-voicechat-s2s-streaming`) | `perception` [session] → `thinker` [session] → `talker` [session] → `code2wav` [session] | `layers/nemo_features.cpp`, `layers/fastconformer.cpp`, `thinker.cpp`, `talker.cpp`, `code2wav.cpp` |

CosyVoice3's stage names are the same as in sglang-omni's `fun_cosyvoice3`. sglang-omni runs
Nemotron as one `asr` stage; here its mel front end, encoder and decoder are a stage each, so that
the CPU work of the first and the last does not hold back the encoder's thread. sglang-omni
also has a second model path for uploaded files, which encodes a whole file in one call. Here a
file and a live stream take the same path: one chunk per encoder call, and the caches carry the
stream into the next.

Cohere's two stages share the decoder's slots. The encoder's stage reserves a slot before it encodes
a request (`SlotLedger`), submits groups on two streams and returns before the device is done; the
decoder's stage waits for the group's event when the request arrives. While more than one group is
queued the decoder steps at most every 100 ms. The stages meet in the model's folder (`Link`), the
shared runtime does not know of it.

Checkpoints:
- **Nemotron, GGUF:** NVIDIA publishes `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` in
  [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b).
  Other GGUFs of this model on Hugging Face use other schemas and do not load.
- **Nemotron, safetensors:** the same repo's `model.safetensors` (F32) with transformers'
  `config.json`, `processor_config.json` and `tokenizer.json`. Its tensors are renamed to the
  GGUF names (`hf_tensor_names()`); every weight matches the GGUF's within Q8_0 rounding, and
  the transcripts match (`tests/test_nemotron.cpp`).
- Neither Nemotron checkpoint needs to store the positional encoding or the mel filterbank:
  the model computes both, as transformers does. NVIDIA's GGUF stores them; they are ignored.
- **Cohere, safetensors:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
  in BF16. `VWEDJAT_TEST_COHERE=<its folder>` compares its 28 samples with the transcripts of Transformers.
- **Cohere, GGUF:** the two files of llama.cpp's converter, `<name>.gguf` (decoder) and `mmproj-<name>.gguf`
  (encoder) next to it. `--model user/name` does not download the second one.
- **CosyVoice3:** has no upstream export. The keys in `cosyvoice_3_tts_streaming.cpp` define what our converter must write.
- **NemotronLabs VoiceChat:** the folder of
  [nvidia/NVIDIA-NemotronLabs-VoiceChat-11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)
  (`config.json` and `model.safetensors` as NeMo writes them, F32, 1632 tensors), with the
  `tokenizer.json` of [nvidia/NVIDIA-Nemotron-Nano-9B-v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2)
  put beside them: the checkpoint does not contain its LLM's tokenizer, and loading says so.
  The model loads (41 GiB on the device; the codec's encoder is not needed) and declares
  `conversation`. Its networks are a class each that keeps a conversation a slot and takes
  several in a call (`VoiceChatLlm`, `VoiceChatTts`, `VoiceChatCodec`, behind the mel front end
  and FastConformer of `layers/`), and each of its four stages runs one of them a frame of
  80 ms a step, on the frames of every conversation that has one waiting:

  | Stage | Its network | A frame in | A frame out |
  |---|---|---|---|
  | `perception` | the mel front end and the encoder (`layers/nemo_features.cpp`, `layers/fastconformer.cpp`) | 1280 PCM samples at 16 kHz | the encoder's frame, 1024 floats |
  | `thinker` | the LLM (`VoiceChatLlm`, `thinker.cpp`) | that frame | the agent's text token of the position |
  | `talker` | the speech generator (`VoiceChatTts`, `talker.cpp`) | that token | it and the frame's 31 audio codes |
  | `code2wav` | the codec's decoder (`VoiceChatCodec`, `code2wav.cpp`) | those | 1764 PCM samples at 22.05 kHz and the token's text |

  A slot holds the caches of a conversation of the longest length, 6144 frames (8 min 11 s):
  3.2 GiB of attention keys and values, so `--s2s.engine.max_slots` (4 by default) is a choice
  of memory. The thinker's and the talker's are a `KVCachePool` each
  (`VoiceChatThinkerKVCachePool`, `VoiceChatTalkerKVCachePool`: [KV cache](kv-cache.md)); the
  Mamba-2 states stay in the LLM and the encoder's window in `layers/fastconformer.cpp`. The
  frame after the last fails its conversation alone: the thinker's scheduler runs it in a batch
  of its own.
  The LLM's matrices can be BF16: the published file keeps bfloat16 values in their float32
  tensors, so `tools/convert/voicechat_to_bf16.py` writes 123 of them in half the bytes
  with no value changed, and the model takes 23.4 GiB on the device in place of 41.0.
  `VoiceChatLlm` accepts BF16 for the weight of a product and for the embedding table, and
  refuses any other type, there or elsewhere. What changes is the products' other operand,
  which ggml reads as bfloat16 beside a BF16 weight: on a GPU from 2 columns on, so a
  conversation alone in a call computes what the float32 file gives it and 8 in a call are
  7.2e-3 from each alone (2.2e-3 with float32 weights, whose products are TF32 from 4 columns
  on); on the CPU at any number of columns, 7.5e-3 from the reference. No token changed in
  either.
  `--parts all` trades the reference's audio for memory. It also rounds the 196 matrices of the
  speech generator's backbone to BF16 (float32 values: this changes them) and writes
  `vwedjat.kv_cache_type = "bf16"` into the folder's `config.json`, which `Params::kv_cache_type`
  reads: both attention caches are then BF16, 1617 MiB a slot in place of 3234, and the weights
  22.3 GiB. `VoiceChatTts` accepts BF16 for the backbone's matrices only; the encoder, the
  layers around the backbone and the codec stay float32 (`bf16_weight()` names what may be
  BF16, and a file with anything else in it is refused). Against the reference on an H100 the
  LLM's output is 1.0e-3 away in place of 3.3e-6 and no text token changes. The speech
  generator's output is up to 1.3e-2 away and its mixture's logits 1.2e-2 (1.6e-5 and 1.9e-4
  with float32), and 5 to 14 of 100 frames computed on the reference's codes have a code that
  is not the reference's, some from another component of the mixture; on its own codes a
  conversation leaves the reference's after 14 to 36 frames. The agent says the same words in
  another rendering of the voice.
  Not written yet, each a `TODO` in the code: a system prompt, a seed and tools per conversation
  (request params do not reach the stages), the user's words (`VoiceChatTranscript` is written
  and compared, but a stage can send the client only the last stage's text), and the rate of
  the output: `Model::sample_rate()` is one number, the input's here, and the agent's audio is
  at 22.05 kHz.
  `tests/test_nemotronlabs_voicechat.cpp` runs the stages on small random weights through the
  pipeline and compares them with the networks called directly. It loads every weight when
  `VWEDJAT_TEST_VOICECHAT` names the folder, and compares every network, a conversation end to
  end and the stages with the reference's tensors when `VWEDJAT_TEST_VOICECHAT_DUMPS` names
  its dump cases ("Compare a network with its reference").

## Layout

```
include/vwedjat/            public API
  proto.hpp                   StagePayload, OmniRequest, RequestState, StreamItem
  config.hpp                  PipelineConfig, StageConfig, AudioChunking
  scheduler.hpp               Scheduler (base), Request, ScheduleBatch, SchedulerKind, SchedulerParams
  schedulers.hpp              the core schedulers and their hooks, make_scheduler(), stage_scheduler()
  model_runner.hpp            ModelRunner, ModelRunnerOutput
  model.hpp                   Model, load_model(), devices
  pipeline.hpp                PipelineRunner, EngineArgs, resolve_pipeline_config()
  client.hpp                  Client
  serve.hpp                   ServerArgs, launch_server()
  metrics.hpp                 Prometheus counters / gauges / histograms, Span, Chrome trace
src/
  core/                       ModelLoader: hparams + weights from GGUF / safetensors, ggml devices, metrics,
                              the CPU count for compute threads (affinity and cgroup quota), GraphRunner, KVCachePool
  layers/                     blocks shared by models: mel filterbank, NeMo's features (audio to log-mel
                              frames), cache-aware FastConformer, RNNT decoder, byte-level BPE tokenizer
  scheduling/                 the Scheduler (request lifecycle), one file per core scheduler, chunked_session.hpp
  pipeline/                   PipelineRunner, Coordinator, Stage, Client, StagePayload, messages
  serve/                      launcher, openai_api, protocol, audio (WAV), model_source (Hugging Face
                              downloads), webui/index.html (the page at GET /, embedded by
                              cmake/embed.cmake)   (library vwedjat_serve)
  models/
    registry.cpp              list of supported models
    <name>/
      <name>.cpp              hparams, pipeline_config(), one ModelRunner per stage, load_<name>()
      <name>.hpp              Params + network classes, shared inside the folder
      <network>.cpp           one file per network
tools/cli/                    the vwedjat command: serve, bench, inspect, devices
tools/convert/                checkpoint converters (Python)
benchmarks/                   accuracy and capacity of a running server over HTTP (Python):
                              datasets, WER, load modes, report; test_benchmarks.py
tests/                        scheduler, pipeline (threaded), model loading, graphs, layers, CPU count, WAV, metrics, downloads
examples/monitoring/          Prometheus + Grafana with the vwedjat dashboard
examples/vkong/               build, benchmark and serve on a rented GPU
cmake/                        ggml, nlohmann_json, cpp-httplib (+ OpenSSL), embed.cmake
```

The engine (library `vwedjat`) takes and returns mono float PCM. File formats (WAV) and
HTTP live in `serve/` (library `vwedjat_serve`), so an app that embeds the engine
does not pull them in.

Only `include/vwedjat/` is public. Code in `src/` includes it as `<vwedjat/...>`, and
includes internal headers as `"pipeline/..."` or `"models/..."`.

## Metrics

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

Benchmarks and the Grafana dashboard: see the README.

## Add a model

Name a model after its Hugging Face repo, without the size, and say how it runs:
`<family>_<version>_<task>_<streaming|offline>`. Folder and C++ namespace use `_`; the id
`arch()` returns (the model id of the API) uses `-` and keeps the version's dot. Example:
[nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
is `src/models/nemotron_3_5_asr_streaming/`, `vwedjat::nemotron_3_5_asr_streaming`, `nemotron-3.5-asr-streaming`.
The `streaming` / `offline` part tells which kind of scheduling the model needs.

1. Create `src/models/<name>/` and copy the layout of an existing model:
   - `<name>.hpp`: `Params` and one class per network, in `namespace vwedjat::<name>`.
   - One `.cpp` per network (`encoder.cpp`, `llm.cpp`, ...).
   - `<name>.cpp`:
     - hparams declared as `Key{"gguf.key", "config.json.path"}`, so both formats load through one
       path. A value in another JSON file of the folder is `"processor_config.json:feature_extractor.n_fft"`;
       a map (vocab, language ids) is `get_str_int_map()`;
     - `matches()`;
     - one `ModelRunner` and one scheduler per stage, named `<Model><Stage>ModelRunner` and
       `<Model><Stage><Core>` (see "Customize a scheduler"). A runner runs its graphs with a `GraphRunner` (`core/graph.hpp`).
       A runner that repeats a few graph shapes gives each a key in `begin(key, max_nodes)`:
       a key keeps its own graph memory, which a CUDA graph needs to be replayed, and its
       graph stays allocated: while `generation(key)` is unchanged it is computed again
       without building it. The memory adds up over the keys (`bytes()`, `release()`);
     - the `Model` class, whose `pipeline_config()` lists the stages and their core schedulers,
       whose `create_scheduler()` and `create_model_runner()` build the stage's scheduler and runner,
       and whose `capabilities()` says which endpoints it serves (`RealtimeTranscription` only for a model
       that decodes audio as it comes). An ASR model that takes whole utterances enables
       `audio_chunking` (and sets its limits), so the server splits long uploads instead of running
       them whole;
     - `load_<name>()` at the end.
   - One set of tensor names, the GGUF's when there is a GGUF. A safetensors checkpoint
     that names them otherwise is mapped with `ml.rename(Format::Safetensors, rules)`
     (regex rules, before the first `require`). Shapes may differ by dimensions of size 1.
   - What the reference computes rather than stores (positional encodings, mel filterbanks)
     is computed here too, with `ml.computed(name, shape, data)` for device tensors. If a
     checkpoint also stores it, `ignore_prefix` it and test that the two agree.
2. In `src/models/registry.cpp`, declare `load_<name>` and add it to `kModels`.
3. List the new `.cpp` files in `src/CMakeLists.txt`.
4. In `tests/test_models.cpp`, add a fake checkpoint and check that it is detected.

When two models share a block (attention, conformer, conv), move it to `src/layers/`.
The pipeline, Client and server need no change for a new model.

## Customize a scheduler

`Scheduler`, the core schedulers and `src/scheduling/` are shared by every model: a
model does not change them. Every stage of a model runs a scheduler of the model's own,
as sglang-omni's `NemotronSessionScheduler` derives from `SessionScheduler`, so that a
model that batches differently (waits a few milliseconds for a fuller batch, groups
requests by shape, caps the batch at the sizes a graph was captured for) changes its own
class and nothing else.

1. In the model's `.cpp`, derive from the core scheduler of the stage's `SchedulerKind`
   (`<vwedjat/schedulers.hpp>`) and name it `<Model><Stage><Core>`, with `name()` the
   same in snake case: `ZipformerOfflineEncoderSimpleScheduler`,
   `zipformer_offline_encoder_simple_scheduler`. Override the hooks that differ (the
   table above), or none. `select()` is final: the steps stay, the hooks change.
   `Request::ready_since` says how long a request has waited; `hold()` returns how long
   to wait for more input.
2. Return it from `Model::create_scheduler(stage)` for its stage. `stage_scheduler()`
   refuses (`std::logic_error`) a stage without one, one that does not derive from the
   stage's core scheduler, one whose name does not end in `_<stage>_<core>`, and one not
   built from `stage.params` (the runner sizes its states by them).
3. Test it with explicit times (`next_batch(batch, &wait, now)`) in
   `tests/test_models.cpp`, and check its name there.

The base checks what a scheduler picks: a request that is not ready, picked twice, in
the wrong phase, or given more units than it has pending is a `std::logic_error`.

When a model needs a hook the core schedulers do not have, or a scheduler useful to
several models, change `src/scheduling/` in a pull request of its own, with tests for
every model it affects: a new core scheduler is a `SchedulerKind` value, a class in
`schedulers.hpp` and `src/scheduling/`, and a case in `make_scheduler()`. Code owners
review it (`.github/CODEOWNERS`).

## Port code from another project

Rewrite networks as plain ggml graph code in this layout; don't vendor another
project's runtime. Keep the original license header on every ported file, and note
that the file was modified.

### Compare a network with its reference

A ported network is compared with what its reference computed for the same checkpoint and
input, tensor by tensor, before its output is: a model that is nearly right still gives most
of the right tokens (`AGENTS.md`, Pitfalls). The reference's tensors come as *dump cases*,
which `tests/voicechat_dumps.hpp` reads. A case is a folder with a `manifest.json` and one
raw little-endian file a tensor, outermost dimension first, without a batch dimension:

```json
{"prompt_len": 8, "positions": 134, "force_bos_position": -1, "wav": "/path/of/the/user_16k.wav",
 "settings": {"speech_generation": {"guidance_scale": 0.2, "noise_scale": 0.0, "top_p_or_k": 1}},
 "tensors": [{"name": "enc", "dtype": "f32", "shape": [126, 1024], "file": "enc.bin"},
             {"name": "text_tokens", "dtype": "i64", "shape": [134], "file": "text_tokens.bin"}]}
```

The cases are made outside this repository, by running the model's published inference code
with forward hooks on its modules: float32 weights and activations, TF32 off, the text
greedy. The PR that adds a comparison records the reference's commit, the checkpoint's
revision, the input and the commands; a case made on another machine has to give the same
bytes twice there before it is compared with anything.

VoiceChat's test reads these cases, all of the first 10 s of one recording of a user:

| Case | What ran | Compared with |
|---|---|---|
| `turn_taking_10s`, `prompt_10s`, `greeting_10s` | the whole model: no system prompt, one of 8 tokens, and the agent's turn started from outside at frame 31 | the mel frames, the LLM position by position (its input, five blocks, both heads), the user's transcript, the speech generator frame by frame on the reference's codes |
| `encoder_stream` | the encoder a chunk a call, on the first case's mel frames | the encoder: a stream is not the pass over a whole recording that the cases above took their frames from |
| `subword_table` | the speech generator's embedding of every text token | the table the engine computes when it loads |
| `<case>_sampled` | the speech generator alone on a case's text tokens, with the checkpoint's sampling and every draw recorded | the speech generator with those draws, and the codec: with the most likely component and no noise the agent is close to silent, so these are the cases with speech |
| `<case>_steps`, `<case>_steps_sampled` | the whole model again with the encoder's streaming steps in place of its one pass, and their sampled twins | a conversation end to end from the audio alone (`test_frame_chain`); the stages on the case without a prompt: the recording through the pipeline gives the reference's text tokens (`test_stages_checkpoint`) |

`wav_stream` in a case is its codes decoded a frame a call, as a live stream decodes them: the
whole-signal decode two frames of the spectrum late.

Three rules of the comparison:
- **Tokens are compared exactly**, except where the reference's own two best logits are
  closer than 1e-3: there either is right, and the test prints the position.
- **Audio codes are near ties by nature** (one in six to ten margins between a codebook's two
  nearest rows is under 1e-3), and a frame's codes are computed from those of the frame
  before. So a frame is given the reference's codes of the frame before, a code may differ
  where the reference's margin is under 1e-2, and a run on its own codes has to follow the
  reference only up to its first such frame.
- **Tensors are compared with a bound** that is about three times what was measured, with the
  measurement in a comment beside it, separately for a GPU where its products are TF32 and for
  the LLM's matrices in BF16.
- **A checkpoint of `voicechat_to_bf16.py --parts all` has rules of its own**: the text tokens
  are still compared exactly, the speech generator's tensors with that checkpoint's bounds,
  and a code may differ anywhere, in at most 40 of 100 frames (14 measured).

`VWEDJAT_TEST_VOICECHAT_DEVICE` names the device (default: the CPU),
`VWEDJAT_TEST_VOICECHAT_ONLY` one of `features`, `encoder`, `llm`, `transcript`, `tts`, `codec`,
`chain` or `stages`, and `VWEDJAT_TEST_VOICECHAT_WAV_OUT` a folder for what the agent says in the end to
end cases, to listen to. All of it takes 12 minutes on a CPU of 224 threads and a minute and
a half on an H100; `chain` alone 3 minutes and half a minute, `stages` alone 4.5 minutes on that
CPU.

## Conventions

- Follow sglang-omni's names for runtime concepts.
- C++17. Build cleanly with `-Wall -Wextra -Wpedantic`.
- Errors: throw `std::runtime_error` for bad input and checkpoints, `NotImplemented` for
  code that is not written yet, and `std::logic_error` for a caller that breaks a contract.
- Every change keeps `ctest` green. Add tests next to the feature.
- Unfinished code is a `// TODO:` that says what is missing.

## Release

A release is a tag `v<version>` on `main`, where `<version>` is the one in
`CMakeLists.txt` (`project(vwedjat VERSION ...)`):

```sh
git checkout main && git pull
git tag v0.0.1 && git push origin v0.0.1
```

`.github/workflows/release.yml` then builds the presets `release-macos-arm64`,
`release-linux-x64` and `release-linux-x64-cuda`, runs the tests, packs each `build/<preset>/bin`
(the binary and ggml's libraries, found next to it through the rpath; the CUDA runtime goes in
a package of its own, `cudart-vwedjat-linux-x64-cuda12`, unpacked into the same folder), runs the
unpacked binary away from the build tree and checks that every library it loads is in the package
or the system's (glibc, libstdc++, libgcc, libgomp, the NVIDIA driver), and publishes a GitHub
release with the packages and `SHA256SUMS`. A tag that does not match the version stops
the workflow. A pull request that touches the build runs the same jobs without publishing.

The CI machines have no GPU: before releasing, run the CUDA package of the pull request's run on a
GPU (`vwedjat devices`, one transcription). To release again, raise the version in a pull
request, merge it, and tag.

To publish the packages a run already built instead of building them again (the CUDA package
takes an hour), run `.github/workflows/publish.yml` on `main` with that run's id; it creates the
tag and the release:

```sh
gh workflow run publish.yml --ref main -f run_id=<Release run id> -f tag=v0.0.1
```

Its packages report the commit the run built (for a pull request, its merge commit), not the
tag's.
