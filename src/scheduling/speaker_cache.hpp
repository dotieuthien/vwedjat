#pragma once

// What models computed from the recordings of speakers (sglang_omni/scheduling/speaker_cache.py):
// a runner looks here before it encodes BatchItem::speaker, and keeps the result here.
//
//     const SpeakerCacheKey key{"my-model", item.speaker->id, "embedding"};
//     auto embedding = speaker_artifact_cache().get(key);
//     if (!embedding) {
//         embedding = std::make_shared<const StagePayload>(encode(item.speaker->pcm));
//         speaker_artifact_cache().put(key, embedding);
//     }

#include <vwedjat/proto.hpp>

#include <cstddef>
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
    std::string model_type;    // Model::arch()
    std::string speaker_id;    // SpeakerReference::id
    std::string artifact_kind; // "embedding", "speech_tokens": the model's own names

    bool operator<(const SpeakerCacheKey & o) const {
        return std::tie(speaker_id, model_type, artifact_kind) < std::tie(o.speaker_id, o.model_type, o.artifact_kind);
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

    size_t bytes() const;

private:
    using Entry = std::pair<SpeakerCacheKey, std::shared_ptr<const StagePayload>>;

    void erase(std::map<SpeakerCacheKey, std::list<Entry>::iterator>::iterator it);

    const size_t       max_bytes_;
    mutable std::mutex mu_;
    std::list<Entry>   entries_; // the last used first
    std::map<SpeakerCacheKey, std::list<Entry>::iterator> index_;
    size_t             bytes_ = 0;
    std::set<std::string> deleted_; // ids are not used again
};

// the one of the process, 512 MiB
SpeakerArtifactCache & speaker_artifact_cache();

} // namespace vwedjat
