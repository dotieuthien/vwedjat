# Scheduler design in vwedjat

Read [the base contract](../../../../include/vwedjat/scheduler.hpp), [the core hooks](../../../../include/vwedjat/schedulers.hpp) and [stage validation](../../../../src/scheduling/scheduler.cpp) in the current checkout. Verify a hook exists before using it.

## Choose by how input arrives and work completes

| Workload | Core class | Existing stage |
| --- | --- | --- |
| Whole closed input in one step | SimpleScheduler | Zipformer offline encoder and decoder, CosyVoice3 preprocessing |
| Client appends input to an open session | SessionScheduler | Nemotron features, Zipformer streaming ASR |
| Upstream stage emits incremental input | StreamingSimpleScheduler | Nemotron encoder and decoder |
| Autoregressive generation with prefill and token decoding | OmniScheduler | CosyVoice3 tts_engine |
| Speech tokens to audio with distinct initial and subsequent chunk sizes | StreamingVocoderScheduler | CosyVoice3 vocoder |

StreamingVocoderScheduler derives from StreamingSimpleScheduler. The other four core classes derive from Scheduler. A stage called decoder can use SimpleScheduler, StreamingSimpleScheduler or another core depending on its input contract. A streaming flush in Phase::Decode has different semantics from an autoregressive decode token.

## Implement a stage

1. Write down stage name, upstream source, input unit, completion condition, output unit and next stage. Mirror the model's existing stage names. Split stages when they have distinct scheduling or execution needs. Several network components can share one stage.
2. Set the matching SchedulerKind and SchedulerParams in pipeline_config(). Declare served endpoints in capabilities(). Verify the task overrides in resolve_pipeline_config() and the resulting inspect output.
3. Give every stage a model-local subclass named `<Model><Stage><Core>`, even when its only override is name(). Use the same model and stage prefix on its runner. Derive from the declared core. Keep lifecycle bookkeeping in the base class.
4. Dispatch create_scheduler() and create_model_runner() by stage name. Construct from the resolved stage.params. Pass model constants as extra constructor inputs only when needed. Reject unknown stages. Avoid raw core instances, copies of an existing selection loop and model-name conditions in shared code.
5. Use stage_scheduler() in integration tests. It checks inheritance, name suffix and parameter equality. Test behavior separately. A valid type alone does not guarantee fairness or correctness.

Example from the offline decoder, which accepts the default policy:

```cpp
class ZipformerOfflineDecoderSimpleScheduler : public SimpleScheduler {
public:
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "zipformer_offline_decoder_simple_scheduler"; }
};
```

The factory returns `std::make_unique<ZipformerOfflineDecoderSimpleScheduler>(stage.params)` for the decoder. Do not copy the encoder policy just because both stages use the same core.

## Select the narrowest extension

- Eligibility belongs in `is_ready()`. Include short final inputs and flush behavior. Check cache boundaries before requiring a full chunk.
- For SimpleScheduler, keep the oldest ready request first. Where available, `order_tail()` can reorder the remaining candidates. `fits()` controls admission to a nonempty batch. The first refusal ends this batch. A longer first item can run alone.
- For SessionScheduler and StreamingSimpleScheduler, `before()` orders candidates, `plan()` sees the ready set, `step_units()` sizes a request and `fits()` can skip a candidate. Keep sorting deterministic. Tie-breaking within a priority group cannot prevent starvation across groups.
- Add a wait through `hold()` only with a measured reason and an explicit bound. Check single-request latency and newly ready work.
- Use `prefill_units()` for Omni prefill sizing and `chunk_of()` for vocoder chunk sizing. Keep graph layout and device calls inside the runner.
- If a hook is missing, first check whether the policy belongs in the runner. Propose a minimal generic extension in a separate shared-runtime PR with default behavior tests. Preserve the cost of the default path.

## Review by counterexample

- **Limits.** Compare max_slots (active state), max_batch_size (selected items) and max_batch_units (stage-specific work). Check PCM samples versus mel elements, encoder elements or tokens. Task-level overrides apply to every stage of that task. Admission limits belong to the server.
- **Offline.** Try ten 10 s clips, one 30 s clip, then six 10 s clips. With a 16-item limit and 240 s padded budget, the 16 short clips fit together. Verify the older long clip progresses on the next batch despite new short arrivals. Check ties, a long first clip and a small queue. Count padded work and measure tail latency.
- **Streaming.** Keep a full batch of one-chunk streams ready and one older stream two chunks behind. Track the older stream over many rounds. If it never runs, document the starvation and test a bounded policy before claiming fairness. Preserve cache order within a stream, including multi-chunk calls.
- **State.** Test partial input, close with a short tail, cancellation while busy, failed execution and slot reuse. Verify exactly one completion, no stale output, and no duplicate accounting of padding or overlap.
- **Evidence.** Put generic scheduler tests in tests/test_scheduler.cpp, factory and policy cases in tests/test_models.cpp, lifecycle cases in tests/test_pipeline.cpp and token parity in the model tests. Compare scheduler batch size with actual graph work. Report measured impact separately from expected savings.
