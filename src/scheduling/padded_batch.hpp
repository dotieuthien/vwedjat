#pragma once

// Batches of whole requests padded to the longest of them, for the scheduler of a stage
// that computes them that way (an encoder over whole utterances): what its choose() calls.

#include <vwedjat/scheduler.hpp>

#include <cstdint>
#include <vector>

namespace vwedjat {

// SimpleScheduler::choose(): keeps the requests of similar length that go together. A
// short request next to a long one is mostly padding (56% of the frames of 200 LibriSpeech
// files batched as they came). What is left of `ready` is the oldest request, which is
// never passed over, with the requests next to it in length that give the most real units
// for the time the call takes: its cost before the first unit (`call_units`) plus the
// padded units. The padded size stays within max_batch_units; a longer request runs alone.
// The default fits() then takes them all: it counts the units without the padding.
void choose_by_length(std::vector<const Request *> & ready, const SchedulerParams & params, int64_t call_units);

} // namespace vwedjat
