#include <vwedjat/scheduler.hpp>
#include <vwedjat/schedulers.hpp>

#include "scheduling/chunked_session.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

using namespace vwedjat;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

// whole closed requests, arrival order
static void test_simple() {
    auto s = make_scheduler(SchedulerKind::Simple);
    const RequestId a = s->submit();
    const RequestId b = s->submit();
    s->push_input(a, 5);              // still open: not ready
    s->push_input(b, 3, /*close=*/true);

    ScheduleBatch batch;
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].id == b && batch.items[0].n_units == 3);
    s->commit(batch);
    CHECK(s->pop_done().size() == 1);
}

// encoder chunks from the stage before: each step, all that came of every stream; a
// stream ends once closed and consumed, without a Decode phase
static void test_streaming_simple() {
    SchedulerParams p;
    p.max_batch_units = 10;
    auto s = make_scheduler(SchedulerKind::StreamingSimple, p);

    const RequestId a = s->submit();
    const RequestId b = s->submit();
    const RequestId c = s->submit();
    s->push_input(a, 3);
    s->push_input(b, 6);
    s->push_input(c, 2);

    ScheduleBatch batch;
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2); // c would make 11 units
    CHECK(batch.items[0].id == a && batch.items[0].n_units == 3);
    CHECK(batch.items[1].id == b && batch.items[1].n_units == 6);
    s->commit(batch);

    // c has not run yet: it goes first
    s->push_input(a, 1, /*close=*/true);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2 && batch.items[0].id == c && batch.items[1].id == a);
    CHECK(batch.items[1].pos == 3 && batch.items[1].n_units == 1);
    s->commit(batch);
    const std::vector<Request> done = s->pop_done();
    CHECK(done.size() == 1 && done[0].id == a && done[0].n_past == 4);
    CHECK(!s->next_batch(batch)); // b and c wait for more
}

// SessionScheduler: a session runs what has come of its input, once a step, round-robin,
// and keeps its slot while it waits for more; an upload (input closed) runs whole. Both
// end once their input is consumed.
static void test_session() {
    SchedulerParams p;
    p.max_batch_units = 10;
    auto s = make_scheduler(SchedulerKind::Session, p);

    const RequestId live = s->submit();
    const RequestId file = s->submit();
    s->push_input(live, 3);
    s->push_input(file, 6, /*close=*/true);

    ScheduleBatch batch;
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2);
    CHECK(batch.items[0].id == live && batch.items[0].n_units == 3);
    CHECK(batch.items[1].id == file && batch.items[1].n_units == 6);
    s->commit(batch);
    std::vector<Request> done = s->pop_done();
    CHECK(done.size() == 1 && done[0].id == file); // no Decode phase
    CHECK(!s->next_batch(batch));                  // the session waits for more input
    CHECK(s->find(live) && s->find(live)->n_past == 3);

    // `other` has not run yet: it goes first, and `live` would make 11 units: next step
    const RequestId other = s->submit();
    s->push_input(live, 9);
    s->push_input(other, 2);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].id == other);
    s->commit(batch);
    s->push_input(live, 1, /*close=*/true);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].id == live && batch.items[0].pos == 3 && batch.items[0].n_units == 10);
    s->commit(batch);
    done = s->pop_done();
    CHECK(done.size() == 1 && done[0].id == live && done[0].n_past == 13);
}

// The scheduler of a streaming ASR model, from the chunked_session hooks.
struct TestAsrSessionScheduler : SessionScheduler {
    using SessionScheduler::SessionScheduler;
    const char * name() const override { return "test_asr_session_scheduler"; }
    bool    decodes() const override { return true; }
    bool    is_ready(const Request & r) const override { return chunked_session::is_ready(r, params().chunk); }
    int64_t step_units(const Request & r) const override { return chunked_session::step_units(r, params().chunk); }
    bool    fits(const ScheduleBatch & batch, const Request & r, int64_t n) const override {
        return chunked_session::same_length(batch, r, n) && SessionScheduler::fits(batch, r, n);
    }
};

// streaming ASR: one chunk per stream per step, round-robin, same-length chunks only,
// then Decode items flush a stream until the runner finishes it
static void test_chunked_session() {
    SchedulerParams p;
    p.chunk          = 4;
    p.max_batch_size = 2;
    auto s = std::make_unique<TestAsrSessionScheduler>(p);

    const RequestId a = s->submit();
    const RequestId b = s->submit();
    const RequestId c = s->submit();
    s->push_input(a, 8);
    s->push_input(b, 4);
    s->push_input(c, 3); // less than a chunk: not ready

    ScheduleBatch batch;
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2);
    CHECK(batch.items[0].id == a && batch.items[0].n_units == 4);
    CHECK(batch.items[1].id == b);
    s->commit(batch);

    // c becomes ready once closed; it waited longest, and its 3 frames do not batch with a's 4
    s->push_input(c, 0, /*close=*/true);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].id == c && batch.items[0].n_units == 3);
    s->commit(batch);

    // c's input is consumed: Decode items flush it until the runner finishes it
    CHECK(s->pop_done().empty());
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2);
    CHECK(batch.items[0].id == a && batch.items[0].pos == 4);
    CHECK(batch.items[1].id == c && batch.items[1].phase == Phase::Decode && batch.items[1].n_units == 1);
    s->finish(c);
    s->commit(batch);
    CHECK(s->pop_done().size() == 1);
    CHECK(!s->next_batch(batch));

    // closed exactly at a chunk boundary: still one flush
    const RequestId d = s->submit();
    s->push_input(d, 4, /*close=*/true);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].phase == Phase::Prefill);
    s->commit(batch);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].id == d && batch.items[0].phase == Phase::Decode);
    s->finish(d);
    s->commit(batch);
    CHECK(s->pop_done().size() == 1);
}

// TTS LLM: decode one token each first, then chunked prefill
static void test_omni() {
    SchedulerParams p;
    p.prefill_chunk   = 3;
    p.max_batch_units = 4;
    auto s = make_scheduler(SchedulerKind::Omni, p);

    const RequestId a = s->submit();
    s->push_input(a, 2, /*close=*/true);

    ScheduleBatch batch;
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].phase == Phase::Prefill && batch.items[0].n_units == 2);
    s->commit(batch);
    CHECK(s->find(a)->phase == Phase::Decode);

    const RequestId b = s->submit();
    s->push_input(b, 10, /*close=*/true);

    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2);
    CHECK(batch.items[0].id == a && batch.items[0].phase == Phase::Decode && batch.items[0].n_units == 1);
    CHECK(batch.items[1].id == b && batch.items[1].n_units == 3); // prefill_chunk
    s->commit(batch);

    s->finish(a); // end-of-speech token
    CHECK(s->pop_done().size() == 1);
    CHECK(s->n_active() == 1);
}

// TTS vocoder: small first chunk, then full chunks; new requests go first
static void test_streaming_vocoder() {
    SchedulerParams p;
    p.first_chunk = 2;
    p.chunk       = 5;
    auto s = make_scheduler(SchedulerKind::StreamingVocoder, p);

    const RequestId a = s->submit();
    s->push_input(a, 4);

    ScheduleBatch batch;
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].n_units == 2);
    s->commit(batch);

    CHECK(!s->next_batch(batch)); // 2 left, needs 5

    const RequestId b = s->submit();
    s->push_input(a, 3);
    s->push_input(b, 2);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2);
    CHECK(batch.items[0].id == b && batch.items[0].n_units == 2); // first audio of b first
    CHECK(batch.items[1].id == a && batch.items[1].n_units == 5);
    s->commit(batch);
}

static void test_slots() {
    SchedulerParams p;
    p.max_slots = 1;
    auto s = make_scheduler(SchedulerKind::Session, p);
    const RequestId a = s->submit();
    CHECK(a >= 0);
    CHECK(s->submit() == -1);
    s->cancel(a);
    CHECK(s->submit() >= 0);
}

// every core scheduler's name is the sglang-omni class name in snake case
static void test_names() {
    const std::pair<SchedulerKind, const char *> names[] = {
        {SchedulerKind::Simple, "simple_scheduler"},
        {SchedulerKind::StreamingSimple, "streaming_simple_scheduler"},
        {SchedulerKind::Session, "session_scheduler"},
        {SchedulerKind::Omni, "omni_scheduler"},
        {SchedulerKind::StreamingVocoder, "streaming_vocoder_scheduler"},
    };
    for (const auto & kv : names) CHECK(std::string(make_scheduler(kv.first)->name()) == kv.second);
}

// A model changes a core scheduler through its hooks only: here SimpleScheduler waits
// up to 5 ms for a second request, and StreamingSimpleScheduler takes at most 2 units a step.
struct PairsOrWait : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "pairs_or_wait_scheduler"; }
    Clock::duration hold(const std::vector<const Request *> & ready, Clock::time_point now) const override {
        const Clock::time_point deadline = ready[0]->ready_since + std::chrono::milliseconds(5);
        return ready.size() < 2 && now < deadline ? deadline - now : Clock::duration::zero();
    }
};

// arrange() chooses and orders a step's requests: here the requests as long as the oldest,
// newest first, so that a request of another length between them is passed over.
struct SameLength : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "same_length_scheduler"; }
    void arrange(std::vector<const Request *> & ready) const override {
        const int64_t n = ready.front()->n_pending;
        ready.erase(std::remove_if(ready.begin(), ready.end(), [n](const Request * r) { return r->n_pending != n; }), ready.end());
        std::reverse(ready.begin(), ready.end());
    }
};

struct NoneLeft : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "none_left_scheduler"; }
    void arrange(std::vector<const Request *> & ready) const override { ready.clear(); }
};

struct TwoAtATime : StreamingSimpleScheduler {
    using StreamingSimpleScheduler::StreamingSimpleScheduler;
    const char * name() const override { return "two_at_a_time_scheduler"; }
    int64_t step_units(const Request & r) const override { return std::min<int64_t>(2, r.n_pending); }
};

// plan() sees a step's ready requests before any of them is sized: here 6 units shared
// evenly, so that a request's share depends on how many others run with it.
struct SharedBudget : StreamingSimpleScheduler {
    using StreamingSimpleScheduler::StreamingSimpleScheduler;
    const char * name() const override { return "shared_budget_scheduler"; }
    void plan(const std::vector<const Request *> & ready) override { share = std::max<int64_t>(1, 6 / int64_t(ready.size())); ++plans; }
    int64_t step_units(const Request & r) const override { return std::min(share, r.n_pending); }
    int64_t share = 0;
    int     plans = 0;
};

static void test_plan() {
    SharedBudget s(SchedulerParams{});
    const RequestId a = s.submit();
    s.push_input(a, 10);
    ScheduleBatch batch;
    CHECK(s.next_batch(batch) && batch.items.size() == 1 && batch.items[0].n_units == 6); // alone: all 6
    s.commit(batch);
    const RequestId b = s.submit();
    const RequestId c = s.submit();
    s.push_input(b, 10);
    s.push_input(c, 10);
    CHECK(s.next_batch(batch) && batch.items.size() == 3);
    for (const BatchItem & item : batch.items) CHECK(item.n_units == 2); // three share the 6
    CHECK(s.plans == 2);
    (void)a; (void)b; (void)c;
}

static void test_arrange() {
    SchedulerParams params;
    params.max_batch_units = 8;
    SameLength s(params);
    const int64_t units[] = {4, 9, 4, 4, 9};
    for (int64_t n : units) s.push_input(s.submit(), n, /*close=*/true);
    const RequestId open = s.submit();
    s.push_input(open, 4); // still receiving: arrange() does not see it
    ScheduleBatch batch;
    // the requests of 4 units, newest first; the third does not fit and ends the batch
    CHECK(s.next_batch(batch) && batch.items.size() == 2 && batch.items[0].id == 3 && batch.items[1].id == 2);
    s.commit(batch);
    // the 4 that did not fit, then the two of 9 that were passed over
    CHECK(s.next_batch(batch) && batch.items.size() == 1 && batch.items[0].id == 0);
    s.commit(batch);
    CHECK(s.next_batch(batch) && batch.items.size() == 1 && batch.items[0].id == 4); // 9 units: alone, newest first
    s.commit(batch);
    CHECK(s.next_batch(batch) && batch.items.size() == 1 && batch.items[0].id == 1);
    s.commit(batch);
    CHECK(!s.next_batch(batch));
    CHECK(s.pop_done().size() == 5);

    // a step with ready requests and none arranged would never run them
    NoneLeft none(SchedulerParams{});
    none.push_input(none.submit(), 4, /*close=*/true);
    bool threw = false;
    try {
        none.next_batch(batch);
    } catch (const std::logic_error & e) {
        threw = std::string(e.what()).find("none_left_scheduler") != std::string::npos;
    }
    CHECK(threw);
}

static void test_hooks() {
    using std::chrono::milliseconds;
    const Clock::time_point t0 = Clock::now();
    PairsOrWait s(SchedulerParams{});
    const RequestId a = s.submit(t0);
    s.push_input(a, 4, /*close=*/true, t0);
    ScheduleBatch batch;
    Clock::duration wait;
    CHECK(!s.next_batch(batch, &wait, t0 + milliseconds(1)) && wait == milliseconds(4));
    const RequestId b = s.submit(t0 + milliseconds(2));
    s.push_input(b, 4, /*close=*/true, t0 + milliseconds(2));
    CHECK(s.next_batch(batch, &wait, t0 + milliseconds(2)) && batch.items.size() == 2);
    s.commit(batch);
    CHECK(s.pop_done().size() == 2);
    const RequestId c = s.submit(t0);
    s.push_input(c, 4, /*close=*/true, t0);
    CHECK(s.next_batch(batch, &wait, t0 + milliseconds(5)) && batch.items.size() == 1); // waited long enough

    TwoAtATime t(SchedulerParams{});
    const RequestId d = t.submit();
    t.push_input(d, 5, /*close=*/true);
    for (int64_t n : {2, 2, 1}) {
        CHECK(t.next_batch(batch) && batch.items[0].n_units == n);
        t.commit(batch);
    }
    CHECK(t.pop_done().size() == 1);
}

// A scheduler written from Scheduler itself, to test the base: run once `n` requests have
// input, or once the oldest of them has waited `max_wait`.
struct FillOrWait : Scheduler {
    FillOrWait(size_t n, Clock::duration max_wait) : Scheduler(SchedulerParams{}), n(n), max_wait(max_wait) {}
    const char * name() const override { return "fill_or_wait"; }
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now, ScheduleBatch & out) override {
        std::vector<const Request *> with_input;
        for (const Request * r : ready) {
            if (r->n_pending > 0) with_input.push_back(r);
        }
        if (with_input.empty()) return {};
        Clock::time_point oldest = with_input[0]->ready_since;
        for (const Request * r : with_input) oldest = std::min(oldest, r->ready_since);
        if (with_input.size() < n && now < oldest + max_wait) return oldest + max_wait - now;
        for (const Request * r : with_input) {
            if (out.items.size() == n) break;
            out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, r->n_pending});
        }
        return {};
    }
    size_t          n;
    Clock::duration max_wait;
};

static void test_custom_scheduler() {
    using std::chrono::milliseconds;
    const Clock::time_point t0 = Clock::now();
    FillOrWait s(3, milliseconds(10));
    CHECK(std::string(s.name()) == "fill_or_wait");

    const RequestId a = s.submit(t0);
    const RequestId b = s.submit(t0);
    s.push_input(a, 4, false, t0);
    s.push_input(b, 4, false, t0 + milliseconds(2));

    // two of three: wait until the oldest (a, since t0) has waited 10 ms
    ScheduleBatch batch;
    Clock::duration wait;
    CHECK(!s.next_batch(batch, &wait, t0 + milliseconds(1)) && wait == milliseconds(9));
    CHECK(!s.next_batch(batch, &wait, t0 + milliseconds(4)) && wait == milliseconds(6));
    CHECK(s.next_batch(batch, &wait, t0 + milliseconds(10)));
    CHECK(batch.items.size() == 2 && wait == Clock::duration::zero());
    s.commit(batch, t0 + milliseconds(11));
    CHECK(s.find(a)->ready_since == t0 + milliseconds(11)); // commit restarts the wait

    // three: no wait
    const RequestId c = s.submit(t0 + milliseconds(12));
    for (RequestId id : {a, b, c}) s.push_input(id, 4, false, t0 + milliseconds(12));
    CHECK(s.next_batch(batch, &wait, t0 + milliseconds(12)) && batch.items.size() == 3);
    s.commit(batch);

    // the core schedulers never hold a batch back
    auto session = make_scheduler(SchedulerKind::Session);
    wait = milliseconds(1);
    CHECK(!session->next_batch(batch, &wait) && wait == Clock::duration::zero());
}

// What a scheduler picks is checked, so a wrong one cannot corrupt the bookkeeping.
struct Broken : Scheduler {
    explicit Broken(int mode) : Scheduler(SchedulerParams{}), mode(mode) {}
    const char * name() const override { return "broken"; }
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point, ScheduleBatch & out) override {
        const Request * r = ready.at(0);
        if (mode == 0) out.items.push_back({r->id + 100, r->slot, Phase::Prefill, 0, 1});         // not a request
        if (mode == 1) out.items.push_back({r->id, r->slot, Phase::Prefill, 0, r->n_pending + 1}); // more than pending
        if (mode == 2) for (int i = 0; i < 2; ++i) out.items.push_back({r->id, r->slot, Phase::Prefill, 0, 1}); // twice
        if (mode == 3) out.items.push_back({r->id, r->slot, Phase::Decode, 0, 1});                 // wrong phase
        return {};
    }
    int mode;
};

static void test_broken_scheduler() {
    const char * expected[] = {"is not ready", "units", "twice", "slot or phase"};
    for (int mode = 0; mode < 4; ++mode) {
        Broken s(mode);
        s.push_input(s.submit(), 4);
        ScheduleBatch batch;
        bool threw = false;
        try {
            s.next_batch(batch);
        } catch (const std::logic_error & e) {
            threw = std::string(e.what()).find(expected[mode]) != std::string::npos;
        }
        CHECK(threw);
    }
    bool threw = false;
    SchedulerParams zero;
    zero.max_slots = 0;
    try { SimpleScheduler s(zero); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw);
}

int main() {
    test_simple();
    test_streaming_simple();
    test_session();
    test_chunked_session();
    test_omni();
    test_streaming_vocoder();
    test_slots();
    test_names();
    test_hooks();
    test_arrange();
    test_plan();
    test_custom_scheduler();
    test_broken_scheduler();
    return 0;
}
