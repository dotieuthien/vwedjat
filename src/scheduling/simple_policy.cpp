#include "scheduling/simple_policy.hpp"

namespace vwedjat {

Clock::duration SimplePolicy::select(const std::vector<const Request *> & candidates, Clock::time_point,
                                     ScheduleBatch & out) {
    const bool limited = params_.max_batch_units > 0;
    int64_t    budget  = params_.max_batch_units;
    for (const Request * r : candidates) { // candidates come in arrival order
        if (int(out.items.size()) >= params_.max_batch_seqs) {
            break;
        }
        if (!r->input_closed) {
            continue;
        }
        if (limited && r->n_pending > budget && !out.empty()) {
            break;
        }
        out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, r->n_pending});
        budget -= r->n_pending;
    }
    return {};
}

} // namespace vwedjat
