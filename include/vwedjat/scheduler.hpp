#pragma once

// Per-stage request scheduler (sglang_omni/scheduling/). Every pipeline stage owns one;
// the Coordinator above routes requests between stages and does not batch.
//
// Scheduler, this class, keeps the bookkeeping that is the same for every stage: slots,
// input received and closed, phases, finish / cancel / commit. Its subclasses choose which
// requests run together (select()): the core schedulers of schedulers.hpp, named after
// sglang-omni's, and the subclasses every model derives from those. The Stage's thread drives it:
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

#include <vwedjat/proto.hpp>

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

using RequestId = int64_t;
using Clock     = std::chrono::steady_clock;

// The core scheduler of a stage (schedulers.hpp), named after sglang-omni's.
enum class SchedulerKind {
    Simple,           // SimpleScheduler: whole requests in arrival order (preprocessing)
    StreamingSimple,  // StreamingSimpleScheduler: input streamed by the stage before (encoder chunks)
    Session,          // SessionScheduler: whole requests and sessions, input over time with state (streaming ASR)
    Omni,             // OmniScheduler: autoregressive, decode first, then chunked prefill (TTS LLM)
    StreamingVocoder, // StreamingVocoderScheduler: token chunks -> audio, small first chunk (TTS vocoder)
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

    // The request's parameters (OmniRequest::params). The stage sets it before run_batch,
    // to an empty map for a request without any, and it holds for that call; null in a
    // batch no stage has run.
    const RequestParams * params = nullptr;

    // the recording of the speaker the request is to sound like (OmniRequest::speaker), set
    // as `params` is; null when there is none
    const SpeakerReference * speaker = nullptr;

    // the request's parameter `key`; null when the request does not give it
    const std::string * param(const std::string & key) const {
        if (!params) return nullptr;
        const auto it = params->find(key);
        return it == params->end() ? nullptr : &it->second;
    }

    // A parameter of the speech API, or `otherwise` when the request does not give it. Reading
    // one as what it is not (a temperature as an integer) throws std::logic_error.
    std::string text(SpeechParameter parameter, const std::string & otherwise = "") const;
    double      number(SpeechParameter parameter, double otherwise) const;
    int64_t     integer(SpeechParameter parameter, int64_t otherwise) const;
};

struct ScheduleBatch {
    std::vector<BatchItem> items;

    bool    empty() const { return items.empty(); }
    int64_t n_units() const;
};

// Limits of a stage. max_slots is the Scheduler's; the rest are read by the core
// schedulers and by the hooks models write.
struct SchedulerParams {
    int     max_slots       = 64;   // requests alive at once (states in memory)
    int     max_batch_size  = 16;   // items per batch
    int64_t max_batch_units = 4096; // units per batch
    int64_t chunk           = 1;    // StreamingVocoder, chunked sessions (streaming ASR): units per step
    int64_t first_chunk     = 0;    // StreamingVocoder: first step, 0 = same as chunk
    int64_t prefill_chunk   = 512;  // Omni: max prefill units per request per step
};

class Scheduler {
public:
    virtual ~Scheduler();
    Scheduler(const Scheduler &) = delete;
    Scheduler & operator=(const Scheduler &) = delete;

    // shown in `inspect`, /model_info and the server log
    virtual const char * name() const = 0;
    const SchedulerParams & params() const { return params_; }

    RequestId submit(Clock::time_point now = Clock::now());   // -1 when every slot is taken
    bool push_input(RequestId id, int64_t n_units, bool close = false, Clock::time_point now = Clock::now());
    bool finish(RequestId id);                                // stage reached its end
    bool cancel(RequestId id);

    // false when nothing runs now. `wait`, when given, is set to how long select() asks
    // to wait for more input before it is called again (0: no wait).
    bool next_batch(ScheduleBatch & out, Clock::duration * wait = nullptr, Clock::time_point now = Clock::now());
    void commit(const ScheduleBatch & batch, Clock::time_point now = Clock::now()); // apply the results of next_batch

    std::vector<Request> pop_done();   // finished / cancelled requests
    const Request * find(RequestId id) const;
    size_t n_active() const { return requests_.size(); }

protected:
    explicit Scheduler(const SchedulerParams & params);

    // whether a request goes on to Phase::Decode once its input is consumed (it ends otherwise)
    virtual bool decodes() const { return false; }

    // Fill `out` from `ready`: the requests that are not in a running batch, by id
    // (arrival order); at most one item per request, Prefill items no longer than the
    // request's n_pending. To hold back for more input, leave `out` empty and return how
    // long to wait at most; the stage calls again by then, or earlier when input arrives.
    // Otherwise return zero. next_batch() checks what it picked.
    virtual Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                                   ScheduleBatch & out) = 0;

private:
    void update(Request & req); // move to the next phase or retire

    const SchedulerParams          params_;
    std::map<RequestId, Request>   requests_;
    std::vector<Request>           done_;
    std::vector<int>               free_slots_;
    RequestId                      next_id_ = 0;
    int64_t                        step_    = 0;
};

} // namespace vwedjat
