#include "scheduling/padded_batch.hpp"

#include <algorithm>
#include <cstddef>

namespace vwedjat {

void arrange_by_length(std::vector<const Request *> & ready, const SchedulerParams & params, int64_t call_units) {
    const Request * oldest = ready.front();
    std::stable_sort(ready.begin(), ready.end(), [](const Request * a, const Request * b) { return a->n_pending < b->n_pending; });
    const size_t n = ready.size(), at = size_t(std::find(ready.begin(), ready.end(), oldest) - ready.begin());
    std::vector<int64_t> sum(n + 1, 0); // units of the first i requests by length
    for (size_t i = 0; i < n; ++i) sum[i + 1] = sum[i] + ready[i]->n_pending;

    // every run of neighbours in length that holds the oldest request
    const size_t most = size_t(params.max_batch_size);
    size_t best_lo = at, best_hi = at;
    double best    = -1.0;
    for (size_t lo = at + 1 > most ? at + 1 - most : 0; lo <= at; ++lo) {
        for (size_t hi = at; hi < n && hi - lo < most; ++hi) {
            const int64_t padded = ready[hi]->n_pending * int64_t(hi - lo + 1);
            if (padded > params.max_batch_units && hi > lo) break;
            const double rate = double(sum[hi + 1] - sum[lo]) / double(call_units + padded);
            if (rate > best) {
                best    = rate;
                best_lo = lo;
                best_hi = hi;
            }
        }
    }
    ready.erase(ready.begin() + std::ptrdiff_t(best_hi) + 1, ready.end());
    ready.erase(ready.begin(), ready.begin() + std::ptrdiff_t(best_lo));
}

bool fits_padded(const ScheduleBatch & batch, int64_t n, const SchedulerParams & params) {
    int64_t longest = n;
    for (const BatchItem & item : batch.items) longest = std::max(longest, item.n_units);
    return longest * int64_t(batch.items.size() + 1) <= params.max_batch_units;
}

} // namespace vwedjat
