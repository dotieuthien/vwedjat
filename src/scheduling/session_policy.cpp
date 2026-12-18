#include "scheduling/session_policy.hpp"

#include <algorithm>

namespace vwedjat {

Clock::duration SessionPolicy::select(const std::vector<const Request *> & candidates, Clock::time_point,
                                      ScheduleBatch & out) {
    const int64_t chunk = params_.chunk;

    std::vector<const Request *> ready;
    for (const Request * r : candidates) {
        if (r->phase == Phase::Decode || r->n_pending >= chunk || (r->input_closed && r->n_pending > 0)) {
            ready.push_back(r);
        }
    }

    // longest wait first; never-run streams have last_step = -1
    std::stable_sort(ready.begin(), ready.end(), [](const Request * a, const Request * b) {
        return a->last_step < b->last_step;
    });

    for (const Request * r : ready) {
        if (int(out.items.size()) >= params_.max_batch_seqs) {
            break;
        }
        if (r->phase == Phase::Decode) { // end-of-stream flush: takes no input
            out.items.push_back({r->id, r->slot, Phase::Decode, r->n_past, 1});
            continue;
        }
        out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, std::min(chunk, r->n_pending)});
    }
    return {};
}

} // namespace vwedjat
