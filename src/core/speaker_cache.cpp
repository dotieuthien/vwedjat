#include "core/speaker_cache.hpp"

#include <iterator>

namespace vwedjat {
namespace {

size_t size_of(const StagePayload & p) {
    return p.pcm.size() * sizeof(float) + p.tokens.size() * sizeof(int32_t) + p.text.size() + p.features.size() * sizeof(float);
}

} // namespace

SpeakerArtifactCache::SpeakerArtifactCache(size_t max_bytes) : max_bytes_(max_bytes) {}

std::shared_ptr<const StagePayload> SpeakerArtifactCache::get(const SpeakerCacheKey & key) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = index_.find(key);
    if (it == index_.end()) return nullptr;
    entries_.splice(entries_.begin(), entries_, it->second);
    return it->second->second;
}

void SpeakerArtifactCache::put(const SpeakerCacheKey & key, std::shared_ptr<const StagePayload> artifact) {
    if (!artifact || key.speaker_id.empty() || size_of(*artifact) > max_bytes_) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (deleted_.count(key.speaker_id)) return;
    const auto old = index_.find(key);
    if (old != index_.end()) erase(old);
    bytes_ += size_of(*artifact);
    entries_.emplace_front(key, std::move(artifact));
    index_[key] = entries_.begin();
    while (bytes_ > max_bytes_) erase(index_.find(entries_.back().first));
}

void SpeakerArtifactCache::clear_voice(const std::string & speaker_id) {
    std::lock_guard<std::mutex> lock(mu_);
    deleted_.insert(speaker_id);
    auto it = index_.lower_bound({0, speaker_id}); // the speaker's are together
    while (it != index_.end() && it->first.speaker_id == speaker_id) it = erase(it);
}

void SpeakerArtifactCache::clear_service(uint64_t service) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = index_.begin(); it != index_.end();) it = it->first.service == service ? erase(it) : std::next(it);
}

size_t SpeakerArtifactCache::bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return bytes_;
}

SpeakerArtifactCache::Index::iterator SpeakerArtifactCache::erase(Index::iterator it) {
    bytes_ -= size_of(*it->second->second);
    entries_.erase(it->second);
    return index_.erase(it);
}

SpeakerArtifactCache & speaker_artifact_cache() {
    static SpeakerArtifactCache cache(size_t(512) << 20);
    return cache;
}

} // namespace vwedjat
