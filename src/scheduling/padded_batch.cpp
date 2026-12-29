#include "scheduling/padded_batch.hpp"

#include <algorithm>
#include <cstdlib>

namespace vwedjat {

void order_by_length(const Request & oldest, std::vector<const Request *>::iterator first,
                     std::vector<const Request *>::iterator last) {
    const auto distance = [&](const Request * r) { return std::abs(r->n_pending - oldest.n_pending); };
    std::stable_sort(first, last, [&](const Request * a, const Request * b) { return distance(a) < distance(b); });
}

bool fits_padded(const ScheduleBatch & batch, int64_t n, const SchedulerParams & params, int64_t call_units) {
    const int64_t size = int64_t(batch.items.size());
    int64_t longest = 0, units = 0;
    for (const BatchItem & item : batch.items) {
        longest = std::max(longest, item.n_units);
        units += item.n_units;
    }
    const int64_t padded = std::max(longest, n) * (size + 1);
    if (padded > params.max_batch_units) return false;
    return double(units + n) / double(call_units + padded) >= double(units) / double(call_units + longest * size);
}

} // namespace vwedjat
