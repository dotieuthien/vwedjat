#include <vwedjat/schedulers.hpp>

#include <stdexcept>
#include <string>

namespace vwedjat {

bool SimpleScheduler::fits(const ScheduleBatch & batch, const Request & /*r*/, int64_t n) const {
    return batch.n_units() + n <= params().max_batch_units;
}

Clock::duration SimpleScheduler::select(const std::vector<const Request *> & candidates, Clock::time_point now,
                                        ScheduleBatch & out) {
    std::vector<const Request *> ready;
    for (const Request * r : candidates) { // candidates come in arrival order
        if (is_ready(*r)) ready.push_back(r);
    }
    if (ready.empty()) return {};
    const Clock::duration wait = hold(ready, now);
    if (wait > Clock::duration::zero()) return wait;
    arrange(ready);
    if (ready.empty()) {
        throw std::logic_error(std::string("Scheduler '") + name() + "': arrange() left no request for the step");
    }

    for (const Request * r : ready) {
        if (int(out.items.size()) >= params().max_batch_size) break;
        if (!out.empty() && !fits(out, *r, r->n_pending)) break;
        out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, r->n_pending});
    }
    return {};
}

} // namespace vwedjat
