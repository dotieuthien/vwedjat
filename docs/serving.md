# Serving

[The launcher](../src/serve/launcher.cpp) loads models and exposes their
pipelines to HTTP and WebSocket handlers. The server owns transport, audio
file decoding and endpoint validation. An embedded application can call the
[Client](../include/vwedjat/client.hpp) directly with mono float PCM.

## Routing and admission

The endpoint selects an eligible model through `Model::capabilities()`.
A stage name or the presence of an encoder cannot establish realtime support.

| Endpoint | Capability | Unit of work |
| --- | --- | --- |
| POST `/v1/audio/transcriptions` | `transcription` | A closed upload. Streaming the response changes output delivery. |
| WebSocket `/v1/realtime` | `realtime` | An open input that receives PCM until commit |
| POST `/v1/audio/speech` | `speech` | Text for a compatible TTS pipeline. CosyVoice3 is unfinished. |

[Admission](../src/serve/admission.cpp) limits running and queued requests
per model. When both limits are reached the server returns HTTP 503.
Admission precedes the stage-local limits. An admitted request can still
wait for an encoder slot and later for a decoder slot.

## Audio lifetime

[Upload chunking](../src/serve/transcription_chunking.cpp) follows the model's
`PipelineConfig::audio_chunking`. When enabled, the server can cut a long file
near quiet points, submit independent requests and join their transcripts.
The engine does not automatically split a direct library call this way.

[Realtime](../src/serve/openai_api.cpp) opens one input, appends audio and
closes the input on commit. The pipeline drains before the exchange ends.
One connection currently covers one turn. A network packet may contain a
fraction of a model chunk or several chunks. The model defines readiness.

The [protocol](../src/serve/protocol.hpp) maps engine errors to responses.
Once a streaming response has started, failures must be interpreted through
the stream protocol. See [request lifetime](pipeline.md) for engine behavior.
