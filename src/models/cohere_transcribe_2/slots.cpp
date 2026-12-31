// The slots of the decoder's cache, between the encoder's thread and the decoder's.

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace vwedjat::cohere_transcribe_2 {

SlotLedger::Leases::iterator SlotLedger::give_back(Leases::iterator it) {
    if (it->second.waits) --waiting_;
    if (it->second.lease.slot >= 0) {
        used_[size_t(it->second.lease.slot)] = false;
        ++free_;
    }
    return held_.erase(it);
}

int SlotLedger::lowest() {
    const size_t slot = size_t(std::find(used_.begin(), used_.end(), false) - used_.begin());
    used_.at(slot) = true;
    --free_;
    return int(slot);
}

int SlotLedger::available() {
    std::lock_guard<std::mutex> lock(mu_);
    return std::max(0, free_ - waiting_);
}

std::vector<SlotLedger::Lease> SlotLedger::reserve(int n) {
    std::lock_guard<std::mutex> lock(mu_);
    if (n > free_ - waiting_) {
        throw std::logic_error("cohere-transcribe-2: " + std::to_string(n) + " slots to reserve, " + std::to_string(free_ - waiting_) + " are free");
    }
    std::vector<Lease> out;
    while (int(out.size()) < n) {
        out.push_back({next_id_++, lowest(), 0});
        held_[out.back().id].lease = out.back();
    }
    return out;
}

SlotLedger::Lease SlotLedger::ticket() {
    std::lock_guard<std::mutex> lock(mu_);
    const Lease lease{next_id_++, -1, 0};
    held_[lease.id].lease = lease;
    return lease;
}

void SlotLedger::submitted(int32_t id, int64_t part) {
    std::lock_guard<std::mutex> lock(mu_);
    held_.at(id).lease.part = part;
}

void SlotLedger::drop(const std::vector<Lease> & leases) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const Lease & l : leases) give_back(held_.find(l.id));
}

SlotLedger::Lease SlotLedger::claim(int32_t id) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = held_.find(id);
    if (it == held_.end() || it->second.claimed) {
        throw std::logic_error("cohere-transcribe-2: lease " + std::to_string(id) + " is claimed out of order, or twice");
    }
    for (auto before = held_.begin(); before != it;) {
        before = before->second.claimed ? std::next(before) : give_back(before);
    }
    it->second.claimed = true;
    if (it->second.lease.slot < 0) {
        it->second.waits = true;
        ++waiting_;
    }
    return it->second.lease;
}

bool SlotLedger::seat(Lease & ticket) {
    std::lock_guard<std::mutex> lock(mu_);
    if (free_ == 0) return false;
    Held & held = held_.at(ticket.id);
    held.lease.slot = lowest();
    held.waits      = false;
    --waiting_;
    ticket = held.lease;
    return true;
}

void SlotLedger::release(const Lease & lease) {
    std::lock_guard<std::mutex> lock(mu_);
    give_back(held_.find(lease.id));
}

} // namespace vwedjat::cohere_transcribe_2
