#include "scheduling/omni_scheduler.hpp"

#include <algorithm>

namespace vwedjat {

void OmniScheduler::select(const std::vector<const Request *> & candidates, ScheduleBatch & out) const {
    int64_t budget = params_.max_batch_units;
    auto full = [&] { return budget <= 0 || int(out.items.size()) >= params_.max_batch_seqs; };

    // 1. decode: one token each
    for (const Request * r : candidates) {
        if (full()) return;
        if (r->phase == Phase::Decode) {
            out.items.push_back({r->id, r->slot, Phase::Decode, r->n_generated, 1});
            budget -= 1;
        }
    }

    // 2. prefill with what is left
    for (const Request * r : candidates) {
        if (full()) return;
        if (r->phase == Phase::Prefill && r->n_pending > 0) {
            const int64_t n = std::min({r->n_pending, params_.prefill_chunk, budget});
            out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, n});
            budget -= n;
        }
    }
}

} // namespace vwedjat
