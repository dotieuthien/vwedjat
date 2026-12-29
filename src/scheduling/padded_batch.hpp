#pragma once

// Batches of whole requests padded to the longest of them, for the scheduler of a stage
// that computes them that way (an encoder over whole utterances): what its order_tail()
// and fits() call. A short request next to a long one is mostly padding (56% of the frames
// of 200 LibriSpeech files batched as they came).

#include <vwedjat/scheduler.hpp>

#include <cstdint>
#include <vector>

namespace vwedjat {

// SimpleScheduler::order_tail(): the requests closest in length to the oldest come first,
// those as close as each other in arrival order.
void order_by_length(const Request & oldest, std::vector<const Request *>::iterator first,
                     std::vector<const Request *>::iterator last);

// SimpleScheduler::fits(): whether `n` units join `batch`, which is never empty. They do
// while the batch padded to its longest stays within max_batch_units and they do not lower
// what the call gives for its time: the units of its requests, over what it costs before
// the first unit (`call_units`) plus the padded units. So a request much shorter or longer
// than the batch waits for its like, and a request longer than max_batch_units runs alone.
bool fits_padded(const ScheduleBatch & batch, int64_t n, const SchedulerParams & params, int64_t call_units);

} // namespace vwedjat
