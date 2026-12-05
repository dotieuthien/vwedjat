#include <vwedjat/scheduler.hpp>

#include <cstdio>
#include <cstdlib>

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

// ASR: one chunk per stream per step, round-robin, same-length chunks only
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

    // c becomes ready once closed; it waited longest, and its 3 frames do not batch with a's 4
    s->push_input(c, 0, /*close=*/true);
    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].id == c && batch.items[0].n_units == 3);
    s->commit(batch);
    CHECK(s->pop_done().size() == 1);

    CHECK(s->next_batch(batch));
    CHECK(batch.items.size() == 1 && batch.items[0].id == a && batch.items[0].pos == 4);
    s->commit(batch);
    CHECK(!s->next_batch(batch));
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

int main() {
    test_simple();
    test_session();
    test_omni();
    test_streaming_vocoder();
    test_slots();
    return 0;
}
