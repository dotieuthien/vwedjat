#pragma once

#include <vwedjat/batch_policy.hpp>

namespace vwedjat {

// ASR streaming (Nemotron cache-aware encoder).
//
// - a stream is ready once a full chunk is buffered, or its last (shorter) chunk is
// - one chunk per stream per step: chunk k+1 needs the cache written by chunk k
// - the stream that waited longest goes first (round-robin), so all streams
//   advance at the same rate
// - chunks of any length share a batch: the runner groups what it can run as one graph
// - a batch is limited by max_batch_seqs alone: a session is one unit of work per
//   step whatever its chunk holds, so max_batch_units is not read
// - once the input is closed and consumed, the stream gets Decode items (n_units = 1)
//   until the runner returns finished: the encoder's lookahead still holds audio
//   that only a flush with padding decodes
class SessionPolicy : public BatchPolicy {
public:
    explicit SessionPolicy(const SchedulerParams & params) : params_(params) {}

    const char * name() const override { return "session"; }
    bool decodes() const override { return true; }
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) override;

private:
    const SchedulerParams params_;
};

} // namespace vwedjat
