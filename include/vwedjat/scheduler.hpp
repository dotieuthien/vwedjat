#pragma once

// Per-stage request scheduler: decides which requests run together in the next batch.
// Every pipeline stage owns one (see pipeline.hpp); the kind matches the stage's workload.
// The Stage's thread drives it:
//
//     ScheduleBatch batch;
//     if (sched->next_batch(batch)) {
//         model_runner.run_batch(batch, inputs);
//         sched->commit(batch);
//     }
//
// Work is counted in "units": samples, mel frames, text tokens or speech tokens,
// depending on the stage. The base class keeps the bookkeeping; each kind only
// decides what to pick.
//
// Not thread-safe: only its Stage's thread touches it.
//
// TODO: priorities / deadlines.

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace vwedjat {

using RequestId = int64_t;

enum class SchedulerKind {
    Simple,           // whole requests in arrival order (preprocessing)
    Session,          // streaming input with state per session: one chunk per step (ASR)
    Omni,             // autoregressive: decode first, then chunked prefill (TTS LLM)
    StreamingVocoder, // token chunks -> audio, small first chunk for low latency (TTS vocoder)
};

const char * to_string(SchedulerKind kind);

enum class Phase {
    Prefill, // consuming input
    Decode,  // generating one unit per step
};

struct Request {
    RequestId id    = -1;
    int       slot  = -1; // index of the state / cache this request owns
    Phase     phase = Phase::Prefill;

    int64_t n_pending   = 0; // input units received, not yet processed
    int64_t n_past      = 0; // input units processed
    int64_t n_generated = 0; // units generated in Decode

    bool input_closed = false; // no more input will come
    bool busy         = false; // in a batch that is not committed yet
    bool finished     = false; // stage reached its end (e.g. end-of-speech token)
    bool cancelled    = false;

    int64_t last_step = -1; // step at which it last ran, for round-robin
};

struct BatchItem {
    RequestId id;
    int       slot;
    Phase     phase;
    int64_t   pos;     // first unit of this item within the request
    int64_t   n_units;
};

struct ScheduleBatch {
    std::vector<BatchItem> items;

    bool    empty() const { return items.empty(); }
    int64_t n_units() const;
};

struct SchedulerParams {
    int     max_slots       = 64;   // requests alive at once (states in memory)
    int     max_batch_seqs  = 16;   // items per batch
    int64_t max_batch_units = 4096; // units per batch
    int64_t chunk           = 1;    // Session, StreamingVocoder: units per step
    int64_t first_chunk     = 0;    // StreamingVocoder: first step, 0 = same as chunk
    int64_t prefill_chunk   = 512;  // Omni: max prefill units per request per step
};

class Scheduler {
public:
    explicit Scheduler(const SchedulerParams & params);
    virtual ~Scheduler() = default;

    virtual SchedulerKind kind() const = 0;

    RequestId submit();                                          // -1 when every slot is taken
    bool push_input(RequestId id, int64_t n_units, bool close = false);
    bool finish(RequestId id);                                   // stage reached its end
    bool cancel(RequestId id);

    bool next_batch(ScheduleBatch & out);      // false when nothing can run
    void commit(const ScheduleBatch & batch);  // apply the results of next_batch

    std::vector<Request> pop_done();   // finished / cancelled requests
    const Request * find(RequestId id) const;
    size_t n_active() const { return requests_.size(); }

protected:
    // pick items from runnable requests (never busy); at most one item per request
    virtual void select(const std::vector<const Request *> & candidates, ScheduleBatch & out) const = 0;

    // does a request decode after its input is consumed?
    virtual bool generates() const { return false; }

    const SchedulerParams params_;

private:
    void update(Request & req); // move to the next phase or retire

    std::map<RequestId, Request> requests_;
    std::vector<Request>         done_;
    std::vector<int>             free_slots_;
    RequestId                    next_id_ = 0;
    int64_t                      step_    = 0;
};

std::unique_ptr<Scheduler> make_scheduler(SchedulerKind kind, const SchedulerParams & params = {});

} // namespace vwedjat
