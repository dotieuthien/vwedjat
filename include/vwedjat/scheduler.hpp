#pragma once

// Per-stage request scheduler (sglang_omni/scheduling/): the lifecycle of the requests
// a stage holds. Every pipeline stage owns one; the Coordinator above routes requests
// between stages and does not batch. The scheduler keeps the bookkeeping that is the
// same for every model (slots, input received and closed, phases, finish / cancel /
// commit) and asks its BatchPolicy (batch_policy.hpp), which the model may choose per
// stage, which requests run together. The Stage's thread drives it:
//
//     ScheduleBatch batch;
//     if (sched.next_batch(batch)) {
//         model_runner.run_batch(batch, inputs);
//         sched.commit(batch);
//     }
//
// Work is counted in "units": samples, mel frames, text tokens or speech tokens,
// depending on the stage.
//
// Not thread-safe: only its Stage's thread touches it.
//
// TODO: priorities / deadlines.

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace vwedjat {

using RequestId = int64_t;
using Clock     = std::chrono::steady_clock;

class BatchPolicy;

// The default batch policy of a stage, named after sglang-omni's schedulers.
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

    int64_t           last_step   = -1; // step at which it last ran, for round-robin
    Clock::time_point ready_since;      // last admitted, given input or committed: how long it has waited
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

// Limits of a stage. max_slots is the scheduler's; the rest are read by the batch
// policies (the default ones, and any a model writes).
struct SchedulerParams {
    int     max_slots       = 64;   // requests alive at once (states in memory)
    int     max_batch_seqs  = 16;   // items per batch
    int64_t max_batch_units = 0;    // Simple, Omni, StreamingVocoder: units per batch, 0 = no limit;
                                    // a model sets it for a stage whose batch cost grows with its units
    int64_t chunk           = 1;    // Session, StreamingVocoder: units per step
    int64_t first_chunk     = 0;    // StreamingVocoder: first step, 0 = same as chunk
    int64_t prefill_chunk   = 512;  // Omni: max prefill units per request per step
};

class Scheduler {
public:
    Scheduler(const SchedulerParams & params, std::unique_ptr<BatchPolicy> policy);
    ~Scheduler();
    Scheduler(const Scheduler &) = delete;
    Scheduler & operator=(const Scheduler &) = delete;

    const BatchPolicy & policy() const { return *policy_; }

    RequestId submit(Clock::time_point now = Clock::now());   // -1 when every slot is taken
    bool push_input(RequestId id, int64_t n_units, bool close = false, Clock::time_point now = Clock::now());
    bool finish(RequestId id);                                // stage reached its end
    bool cancel(RequestId id);

    // false when nothing runs now. `wait`, when given, is set to how long the policy
    // asks to wait for more input before it is called again (0: no wait).
    bool next_batch(ScheduleBatch & out, Clock::duration * wait = nullptr, Clock::time_point now = Clock::now());
    void commit(const ScheduleBatch & batch, Clock::time_point now = Clock::now()); // apply the results of next_batch

    std::vector<Request> pop_done();   // finished / cancelled requests
    const Request * find(RequestId id) const;
    size_t n_active() const { return requests_.size(); }

private:
    void update(Request & req); // move to the next phase or retire

    const SchedulerParams          params_;
    std::unique_ptr<BatchPolicy>   policy_;
    std::map<RequestId, Request>   requests_;
    std::vector<Request>           done_;
    std::vector<int>               free_slots_;
    RequestId                      next_id_ = 0;
    int64_t                        step_    = 0;
};

// a scheduler with the default policy of `kind`
std::unique_ptr<Scheduler> make_scheduler(SchedulerKind kind, const SchedulerParams & params = {});

} // namespace vwedjat
