#pragma once

// The memory behind ReferenceEncodeService (core/reference_encoder.hpp), which model
// code uses instead: what was computed from the recordings of speakers, for all models
// (sglang_omni/scheduling/speaker_cache.py).

#include <vwedjat/proto.hpp>

#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>

namespace vwedjat {

struct SpeakerCacheKey {
    uint64_t    service;    // the ReferenceEncodeService that computed it
    std::string speaker_id; // SpeakerReference::id

    bool operator<(const SpeakerCacheKey & o) const {
        return std::tie(speaker_id, service) < std::tie(o.speaker_id, o.service);
    }
};

// Thread-safe; the artifact used least recently goes when the memory is full.
class SpeakerArtifactCache {
public:
    explicit SpeakerArtifactCache(size_t max_bytes);

    std::shared_ptr<const StagePayload> get(const SpeakerCacheKey & key); // null: not here
    // An artifact larger than the whole cache is not kept, nor one of a speaker without an id
    // or whose voice was deleted.
    void put(const SpeakerCacheKey & key, std::shared_ptr<const StagePayload> artifact);

    // The voice was deleted: drops all that was computed from it, for every model, and what
    // a request still running would put after.
    void clear_voice(const std::string & speaker_id);
    void clear_service(uint64_t service);

    size_t bytes() const;

private:
    using Entry = std::pair<SpeakerCacheKey, std::shared_ptr<const StagePayload>>;
    using Index = std::map<SpeakerCacheKey, std::list<Entry>::iterator>;

    Index::iterator erase(Index::iterator it); // the entry after it

    const size_t          max_bytes_;
    mutable std::mutex    mu_;
    std::list<Entry>      entries_; // the last used first
    Index                 index_;
    size_t                bytes_ = 0;
    std::set<std::string> deleted_; // ids are not used again
};

// the one of the process, 512 MiB
SpeakerArtifactCache & speaker_artifact_cache();

} // namespace vwedjat
