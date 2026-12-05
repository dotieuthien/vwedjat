#include "scheduling/session_scheduler.hpp"

#include <algorithm>

namespace vwedjat {

void SessionScheduler::select(const std::vector<const Request *> & candidates, ScheduleBatch & out) const {
    const int64_t chunk = params_.chunk;

    std::vector<const Request *> ready;
    for (const Request * r : candidates) {
        if (r->n_pending >= chunk || (r->input_closed && r->n_pending > 0)) {
            ready.push_back(r);
        }
    }

    // longest wait first; never-run streams have last_step = -1
    std::stable_sort(ready.begin(), ready.end(), [](const Request * a, const Request * b) {
        return a->last_step < b->last_step;
    });

    int64_t shape  = -1;
    int64_t budget = params_.max_batch_units;
    for (const Request * r : ready) {
        if (int(out.items.size()) >= params_.max_batch_seqs) {
            break;
        }
        const int64_t n = std::min(chunk, r->n_pending);
        if (shape >= 0 && n != shape) {
            continue; // different length: next step
        }
        if (n > budget && !out.empty()) {
            break;
        }
        shape = n;
        out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, n});
        budget -= n;
    }
}

} // namespace vwedjat
