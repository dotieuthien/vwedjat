#include "scheduling/simple_scheduler.hpp"

namespace vwedjat {

void SimpleScheduler::select(const std::vector<const Request *> & candidates, ScheduleBatch & out) const {
    int64_t budget = params_.max_batch_units;
    for (const Request * r : candidates) { // candidates come in arrival order
        if (int(out.items.size()) >= params_.max_batch_seqs) {
            break;
        }
        if (!r->input_closed) {
            continue;
        }
        if (r->n_pending > budget && !out.empty()) {
            break;
        }
        out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, r->n_pending});
        budget -= r->n_pending;
    }
}

} // namespace vwedjat
