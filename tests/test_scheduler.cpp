#include <vwedjat/batch_policy.hpp>
#include <vwedjat/scheduler.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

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

// max_batch_units is off unless a stage sets it
static void test_unit_limit_is_opt_in() {
    for (const int64_t limit : {int64_t(0), int64_t(4)}) {
        SchedulerParams p;
        p.max_batch_units = limit;
        auto s = make_scheduler(SchedulerKind::Simple, p);
        const RequestId a = s->submit();
        const RequestId b = s->submit();
        s->push_input(a, 5000, /*close=*/true);
        s->push_input(b, 5000, /*close=*/true);

        ScheduleBatch batch;
        CHECK(s->next_batch(batch));
        CHECK(batch.items[0].id == a && batch.items[0].n_units == 5000); // the first request always runs
        CHECK(batch.items.size() == (limit == 0 ? 2u : 1u));
    }

    // Omni without a limit: prefill is bounded by prefill_chunk and max_batch_seqs only
    SchedulerParams p;
    p.prefill_chunk = 3000;
    auto s = make_scheduler(SchedulerKind::Omni, p);
    const RequestId a = s->submit();
    const RequestId b = s->submit();
    s->push_input(a, 5000, /*close=*/true);
    s->push_input(b, 5000, /*close=*/true);
    ScheduleBatch batch;
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2 && batch.items[0].n_units == 3000 && batch.items[1].n_units == 3000);

    // StreamingVocoder without a limit
    SchedulerParams v;
    v.chunk = 3000;
    auto sv = make_scheduler(SchedulerKind::StreamingVocoder, v);
    const RequestId c = sv->submit();
    const RequestId d = sv->submit();
    sv->push_input(c, 3000);
    sv->push_input(d, 3000);
    CHECK(sv->next_batch(batch));
    CHECK(batch.items.size() == 2);
}

// ASR: one chunk per stream per step, round-robin, whatever the chunks' lengths
static void test_session() {
    SchedulerParams p;
    p.chunk          = 4;
    p.max_batch_seqs = 2;
    auto s = make_scheduler(SchedulerKind::Session, p);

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

    // c becomes ready once closed; it waited longest, and its 3 frames batch with a's 4
    s->push_input(c, 0, /*close=*/true);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2);
    CHECK(batch.items[0].id == c && batch.items[0].n_units == 3);
    CHECK(batch.items[1].id == a && batch.items[1].pos == 4 && batch.items[1].n_units == 4);
    s->commit(batch);

    // c's input is consumed: Decode items flush it until the runner finishes it
    CHECK(s->pop_done().empty());
    s->push_input(a, 4);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 2);
    CHECK(batch.items[0].id == a && batch.items[0].pos == 8);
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

// Sessions: a chunk larger than max_batch_units does not keep streams out of a batch
static void test_session_ignores_unit_budget() {
    SchedulerParams p;
    p.chunk           = 8;
    p.max_batch_units = 4;
    auto s = make_scheduler(SchedulerKind::Session, p);

    const RequestId a = s->submit();
    const RequestId b = s->submit();
    const RequestId c = s->submit();
    s->push_input(a, 8);
    s->push_input(b, 8);
    s->push_input(c, 8);

    ScheduleBatch batch;
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 3);
    CHECK(batch.items[0].id == a && batch.items[1].id == b && batch.items[2].id == c);
    CHECK(batch.items[0].n_units == 8 && batch.n_units() == 24);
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

// A policy written outside the framework, as a model would: run once `n` requests have
// input, or once the oldest of them has waited `max_wait`.
struct FillOrWait : BatchPolicy {
    FillOrWait(size_t n, Clock::duration max_wait) : n(n), max_wait(max_wait) {}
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

static void test_custom_policy() {
    using std::chrono::milliseconds;
    const Clock::time_point t0 = Clock::now();
    Scheduler s(SchedulerParams{}, std::make_unique<FillOrWait>(3, milliseconds(10)));
    CHECK(std::string(s.policy().name()) == "fill_or_wait");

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

    // the default policies never hold a batch back
    auto session = make_scheduler(SchedulerKind::Session);
    CHECK(std::string(session->policy().name()) == "session");
    wait = milliseconds(1);
    CHECK(!session->next_batch(batch, &wait) && wait == Clock::duration::zero());
}

// What a policy picks is checked, so a wrong one cannot corrupt the bookkeeping.
struct Broken : BatchPolicy {
    explicit Broken(int mode) : mode(mode) {}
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

static void test_broken_policy() {
    const char * expected[] = {"is not ready", "units", "twice", "slot or phase"};
    for (int mode = 0; mode < 4; ++mode) {
        Scheduler s(SchedulerParams{}, std::make_unique<Broken>(mode));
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
    try { Scheduler s(SchedulerParams{}, nullptr); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw);
}

int main() {
    test_simple();
    test_unit_limit_is_opt_in();
    test_session();
    test_session_ignores_unit_budget();
    test_omni();
    test_streaming_vocoder();
    test_slots();
    test_custom_policy();
    test_broken_policy();
    return 0;
}
