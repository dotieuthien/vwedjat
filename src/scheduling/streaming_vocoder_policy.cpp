#include "scheduling/streaming_vocoder_policy.hpp"

#include <algorithm>

namespace vwedjat {

Clock::duration StreamingVocoderPolicy::select(const std::vector<const Request *> & candidates, Clock::time_point,
                                               ScheduleBatch & out) {
    auto chunk_of = [this](const Request * r) {
        return r->n_past == 0 && params_.first_chunk > 0 ? params_.first_chunk : params_.chunk;
    };

    std::vector<const Request *> ready;
    for (const Request * r : candidates) {
        if (r->n_pending >= chunk_of(r) || (r->input_closed && r->n_pending > 0)) {
            ready.push_back(r);
        }
    }

    // requests that have not produced audio yet first, then longest wait
    std::stable_sort(ready.begin(), ready.end(), [](const Request * a, const Request * b) {
        if ((a->n_past == 0) != (b->n_past == 0)) return a->n_past == 0;
        return a->last_step < b->last_step;
    });

    const bool limited = params_.max_batch_units > 0;
    int64_t    budget  = params_.max_batch_units;
    for (const Request * r : ready) {
        if (int(out.items.size()) >= params_.max_batch_seqs) {
            break;
        }
        const int64_t n = std::min(chunk_of(r), r->n_pending);
        if (limited && n > budget && !out.empty()) {
            break;
        }
        out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, n});
        budget -= n;
    }
    return {};
}

} // namespace vwedjat
