# ASR pipelines

The defaults below come from each model's `pipeline_config()` and
[SchedulerParams](../include/vwedjat/scheduler.hpp). Slots bound live request
state per stage. Batch size bounds the number of items in one scheduler step.
A work budget may reduce that number further. None of these limits by itself
establishes how many clients the server can serve within a latency target.

| Model and stage | Scheduler reported by the model | Slots | Max batch | Input per selected request |
| --- | --- | ---: | ---: | --- |
| Zipformer · encoder | `zipformer_offline_encoder_simple_scheduler` | 128 | 32 | Whole clip in PCM samples |
| Zipformer · decoder | `zipformer_offline_decoder_simple_scheduler` | 128 | 64 | All encoder features for the clip |
| Nemotron · features | `nemotron_features_session_scheduler` | 64 | 16 | Available PCM up to 32 model chunks |
| Nemotron · encoder | `nemotron_encoder_streaming_simple_scheduler` | 64 | 16 | One chunk of mel features |
| Nemotron · decoder | `nemotron_decoder_streaming_simple_scheduler` | 64 | 16 | One chunk of encoder output |

Use `vwedjat inspect --model <path>` to check the resolved limits. For example,
`--asr.engine.max_batch_size 32` replaces the limit on **both** Zipformer stages,
including its 64-item decoder. The stage work budgets still apply.

## Zipformer offline

[Zipformer](../src/models/zipformer_asr_offline/zipformer_asr_offline.cpp)
accepts file transcriptions. The encoder runner computes fbank and runs the
encoder in one stage. The decoder runs greedy transducer search. Both derive
their schedulers from [SimpleScheduler](../src/scheduling/simple_scheduler.cpp).

The oldest ready clip anchors the encoder batch. The scheduler sorts the rest
by distance from that clip's sample count, preserving arrival order for ties.
It stops at the first candidate that would exceed the padded budget or the
item limit. The first request can run alone even if it exceeds the budget.

| Equal clip length | Padded audio budget | Max encoder items per step |
| --- | ---: | ---: |
| 5 s | 240 s | 32 (item limit) |
| 10 s | 240 s | 24 |
| 15 s | 240 s | 16 |
| 30 s | 240 s | 8 |

For mixed lengths, one 30-second clip and eight 5-second clips contain only
70 seconds of speech input, but a nine-item padded batch would cost 270 seconds.
With the long clip first, only seven short clips fit alongside it. The decoder
sums actual feature floats, up to `64 × 30 × 25 × joiner_dim` per batch.

## Nemotron streaming

[Nemotron](../src/models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.cpp)
uses the same three stages for file uploads and live audio. The features
stage can consume the PCM available so far. The encoder waits for the model's
first chunk threshold and then for each subsequent chunk. A closed input
allows a final partial chunk and flush.

If stream A has three chunks queued and B has one, the encoder can run
`[A1, B1]`, then `[A2]`, then `[A3]`. Each chunk needs the state left by
the preceding chunk of its stream. The encoder retains attention K/V and
convolution history. The RNN-T decoder retains LSTM and predictor state.
Neither the network packet size nor the features stage's larger input limit
changes the one-chunk rule in the encoder and decoder.

## Cohere Transcribe 2

The two-stage implementation computes features inside the encoder. The
experimental three-stage variant below schedules feature extraction separately.

`CohereAsrFeaturesSimpleScheduler` isolates oversized clips. The features
runner computes mel frames on the CPU so it can prepare the next batch
while the encoder runs. `CohereAsrEncoderSimpleScheduler` groups clips by
length and bounds the padded batch in mel floats.

`CohereAsrDecoderOmniScheduler` receives a complete projected source in
prefill. The runner projects cross K/V once, consumes the prompt and keeps
self K/V between steps. The decoder has 16 slots and 16 items per batch.
A finished sequence frees capacity for another clip while its peers continue.
Zipformer's transducer search finishes inside the runner call instead.

The decoder counts encoder floats during prefill and tokens during decode.
It uses `kNoUnitLimit` because a finite budget can split a source. See
[batch selection](scheduler.md) and [attention state](kv-cache.md).
