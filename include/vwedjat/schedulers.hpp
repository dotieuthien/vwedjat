#pragma once
// The core schedulers, after sglang-omni's (sglang_omni/scheduling/). They are the same for
// every model: a model never runs one of them as it is, nor changes them. Each stage of a
// model runs a scheduler of the model's own, returned by Model::create_scheduler(), that
// derives from the core scheduler its StageConfig::scheduler names and overrides the hooks
// it needs (none, if the core behaviour suits it). select() is final in each core
// scheduler, so a subclass changes the hooks, not the steps.
//
// A model's scheduler is named <Model><Stage><Core>: the model, the stage and the core
// scheduler it derives from, so that the name says where it runs and what it is.
// name() is the same in snake case, and stage_scheduler() refuses one that does not end
// in _<stage>_<core>:
//
//     // stage "encoder", SchedulerKind::Simple
//     class MyModelEncoderSimpleScheduler : public SimpleScheduler {
//     public:
//         using SimpleScheduler::SimpleScheduler;
//         const char * name() const override { return "my_model_encoder_simple_scheduler"; }
//     protected:
//         bool fits(const ScheduleBatch & batch, const Request & r, int64_t n) const override { ... }
//     };
//
//     Scheduler
//       SimpleScheduler
//       SessionScheduler
//       StreamingSimpleScheduler
//         StreamingVocoderScheduler
//       OmniScheduler
//
// Unlike sglang-omni, SessionScheduler does not derive from SimpleScheduler: there the
// latter holds the inbox and the loop, which here are the Scheduler's and the Stage's.

#include <vwedjat/scheduler.hpp>

#include <memory>
#include <vector>

namespace vwedjat {

class Model;
struct StageConfig;

// Whole requests in arrival order: preprocessing, one-shot encoders. Each step takes the
// ready requests in arrival order, all of each one's input, until one does not fit. A
// model that batches by shape chooses and orders a step's requests in arrange().
class SimpleScheduler : public Scheduler {
public:
    explicit SimpleScheduler(const SchedulerParams & params) : Scheduler(params) {}
    const char * name() const override { return "simple_scheduler"; }

protected:
    // may run: all its input has come
    virtual bool is_ready(const Request & r) const { return r.input_closed; }
    // The requests a step takes and their order. `ready` holds the requests that may run,
    // in arrival order, never empty: remove and reorder them, leaving at least one
    // (std::logic_error otherwise). The batch takes them in that order until one does not
    // fit. A scheduler that batches by shape keeps the requests that go together; one
    // that keeps leaving the oldest out starves it. Default: all of them, in arrival order.
    virtual void arrange(std::vector<const Request *> & /*ready*/) const {}
    // whether `n` units of `r` join `batch`, which is never empty: the first request of
    // the step always runs. Here the first request that does not ends the batch, so a
    // long one is not passed over. Default: within max_batch_units.
    virtual bool fits(const ScheduleBatch & batch, const Request & r, int64_t n) const;
    // `ready`: the requests that may run, never empty. How long to wait for more before
    // running them; zero runs now.
    virtual Clock::duration hold(const std::vector<const Request *> & /*ready*/, Clock::time_point /*now*/) const {
        return {};
    }

private:
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) final;
};

// The entry stage of a model that takes live input (a microphone) as well as whole
// requests (an upload): a session's input comes over time while its state stays in the
// slot. Each step runs every ready request once, in before() order, with step_units() of
// its input; one that does not fit waits for the next step. A request ends once its
// input is closed and consumed; a model whose stage still has output then (a flush)
// overrides decodes() and gets Decode items (n_units = 1) until its runner calls finish().
// TODO: sessions that outlive a request (several turns), and control events
class SessionScheduler : public Scheduler {
public:
    explicit SessionScheduler(const SchedulerParams & params) : Scheduler(params) {}
    const char * name() const override { return "session_scheduler"; }

protected:
    // may run: it has input, or it is in Phase::Decode
    virtual bool is_ready(const Request & r) const { return r.phase == Phase::Decode || r.n_pending > 0; }
    // the units a ready request runs this step, 1..n_pending. Default: all it has.
    virtual int64_t step_units(const Request & r) const { return r.n_pending; }
    // the order ready requests run in (a stable sort). Default: longest since it last ran first.
    virtual bool before(const Request & a, const Request & b) const { return a.last_step < b.last_step; }
    // whether `n` units of `r` (1 in Phase::Decode) join `batch`, which is never empty.
    // Default: within max_batch_units.
    virtual bool fits(const ScheduleBatch & batch, const Request & r, int64_t n) const;
    // as SimpleScheduler::hold; `ready` is in before() order
    virtual Clock::duration hold(const std::vector<const Request *> & /*ready*/, Clock::time_point /*now*/) const {
        return {};
    }
    // called once a step with the ready requests, in before() order, before step_units()
    // and fits(): a scheduler that shares a step between its requests works it out here
    virtual void plan(const std::vector<const Request *> & /*ready*/) {}

private:
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) final;
};

// Input a stage receives a bit at a time within one request: the chunks the stage before
// emits. Each step runs every ready request once, in before() order, with step_units()
// of its input; one that does not fit waits for the next step. A request ends once its
// input is closed and consumed.
class StreamingSimpleScheduler : public Scheduler {
public:
    explicit StreamingSimpleScheduler(const SchedulerParams & params) : Scheduler(params) {}
    const char * name() const override { return "streaming_simple_scheduler"; }

protected:
    // may run: it has input, or it is in Phase::Decode
    virtual bool is_ready(const Request & r) const { return r.phase == Phase::Decode || r.n_pending > 0; }
    // the units a ready request runs this step, 1..n_pending. Default: all it has.
    virtual int64_t step_units(const Request & r) const { return r.n_pending; }
    // the order ready requests run in (a stable sort). Default: longest since it last ran first.
    virtual bool before(const Request & a, const Request & b) const { return a.last_step < b.last_step; }
    // whether `n` units of `r` (1 in Phase::Decode) join `batch`, which is never empty.
    // Default: within max_batch_units.
    virtual bool fits(const ScheduleBatch & batch, const Request & r, int64_t n) const;
    // as SimpleScheduler::hold; `ready` is in before() order
    virtual Clock::duration hold(const std::vector<const Request *> & /*ready*/, Clock::time_point /*now*/) const {
        return {};
    }
    // called once a step with the ready requests, in before() order, before step_units()
    // and fits(): a scheduler that shares a step between its requests works it out here
    virtual void plan(const std::vector<const Request *> & /*ready*/) {}

private:
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) final;
};

// Speech tokens -> audio. A request's first chunk is small (params.first_chunk) so that
// audio starts early; later ones are params.chunk. Requests with no audio out yet go
// first, then the one that waited longest.
class StreamingVocoderScheduler : public StreamingSimpleScheduler {
public:
    explicit StreamingVocoderScheduler(const SchedulerParams & params) : StreamingSimpleScheduler(params) {}
    const char * name() const override { return "streaming_vocoder_scheduler"; }

protected:
    // the chunk of `r` this step
    virtual int64_t chunk_of(const Request & r) const;

    bool    is_ready(const Request & r) const override;
    int64_t step_units(const Request & r) const override;
    bool    before(const Request & a, const Request & b) const override;
};

// Autoregressive generation: the TTS LLM. Each step gives one Decode unit to every
// decoding request first, then chunked prefill with what is left of max_batch_units. A
// request decodes until the runner calls finish() (end-of-speech token).
class OmniScheduler : public Scheduler {
public:
    explicit OmniScheduler(const SchedulerParams & params) : Scheduler(params) {}
    const char * name() const override { return "omni_scheduler"; }

protected:
    bool decodes() const override { return true; }
    // prefill units of `r` this step, before the batch budget cuts them. Default: up to
    // params.prefill_chunk.
    virtual int64_t prefill_units(const Request & r) const;

private:
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) final;
};

// the core scheduler of `kind`: what a model's own derives from
std::unique_ptr<Scheduler> make_scheduler(SchedulerKind kind, const SchedulerParams & params = {});

// The scheduler a stage of `model` runs: the model's own (Model::create_scheduler). Throws
// std::logic_error when the model has none, when it does not derive from the core
// scheduler of stage.scheduler, when its name does not end in _<stage>_<core>, or when
// its params differ from stage.params.
std::unique_ptr<Scheduler> stage_scheduler(const Model & model, const StageConfig & stage);

} // namespace vwedjat
