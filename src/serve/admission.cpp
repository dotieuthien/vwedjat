#include "serve/admission.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace vwedjat::serve {

std::shared_ptr<Admission> Admission::create(int max_running, int max_queued) {
    if (max_running < 1) throw std::invalid_argument("--max-running-requests must be at least 1, got " + std::to_string(max_running));
    if (max_queued < 0) throw std::invalid_argument("--max-queued-requests must be at least 0, got " + std::to_string(max_queued));
    return std::shared_ptr<Admission>(new Admission(max_running, max_queued));
}

std::shared_ptr<Admission> Admission::for_model(const PipelineConfig & config, Task task, int max_running, int max_queued) {
    if (task != Task::S2S) return create(max_running, max_queued);
    create(max_running, max_queued); // the same checks of the arguments
    int slots = max_running;
    for (const StageConfig & s : config.stages) slots = std::min(slots, s.params.max_slots);
    return create(slots, 0);
}

std::shared_ptr<void> Admission::enter() {
    std::unique_lock<std::mutex> lock(mu_);
    const bool waiting_before = serving_ != next_ticket_;
    if (!waiting_before && running_ < max_running_) {
        ++running_;
    } else {
        if (int64_t(next_ticket_ - serving_) >= max_queued_) return nullptr;
        const uint64_t ticket = next_ticket_++;
        cv_.wait(lock, [&] { return ticket == serving_ && running_ < max_running_; });
        ++serving_;
        ++running_;
        cv_.notify_all(); // the next in line may fit too
    }
    // the place keeps the admission alive, whoever drops it last
    auto self = shared_from_this();
    return std::shared_ptr<void>(static_cast<void *>(this), [self](void *) { self->leave(); });
}

void Admission::leave() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        --running_;
    }
    cv_.notify_all();
}

int Admission::running() const {
    std::lock_guard<std::mutex> lock(mu_);
    return running_;
}

int Admission::queued() const {
    std::lock_guard<std::mutex> lock(mu_);
    return int(next_ticket_ - serving_);
}

} // namespace vwedjat::serve
