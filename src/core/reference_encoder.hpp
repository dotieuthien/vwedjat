#pragma once

// Encodes the recordings of speakers once (sglang_omni/scheduling/reference_encoder.py): an
// artifact is kept for later requests, and requests that need the same one at the same time
// share the work. A model has a service for each encoder, as a member of its runner:
//
//     ReferenceEncodeService::Speakers speakers;
//     for (const BatchItem & item : batch.items) speakers.push_back(item.speaker); // may be null
//     const auto voices = references_.get_or_encode(speakers, [&](const auto & recordings) {
//         return encode(recordings); // the model's network: one StagePayload per recording, in order
//     });
//     // voices[i] is of batch.items[i]
//
// The batches are the scheduler's: there is no queue here, and `encode` runs on the
// caller's thread.

#include <vwedjat/proto.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace vwedjat {

// Thread-safe. What it computed is in the SpeakerArtifactCache, for this service only, so
// two models never get each other's; it goes with the service or when the voice is deleted.
class ReferenceEncodeService {
public:
    using Artifact = std::shared_ptr<const StagePayload>;
    using Speakers = std::vector<const SpeakerReference *>;

    ReferenceEncodeService();
    ~ReferenceEncodeService();
    ReferenceEncodeService(const ReferenceEncodeService &)             = delete;
    ReferenceEncodeService & operator=(const ReferenceEncodeService &) = delete;

    // An artifact per entry of `speakers`, in order; null for a null entry. `encode` gets the
    // recordings that are not encoded yet, each once and none of them null, and returns a
    // StagePayload for each, in order; it is not called when there are none. When it throws,
    // so does this, here and for the callers that wait for the same recordings, and the next
    // call tries again. A recording without an id is encoded each time.
    std::vector<Artifact> get_or_encode(const Speakers & speakers,
                                        const std::function<std::vector<StagePayload>(const Speakers & recordings)> & encode);

    // the same for one input that is not a SpeakerReference yet
    Artifact get_or_encode(const std::string & speaker_id, const std::function<StagePayload()> & encode);

private:
    // `encode` gets indices of `ids`
    std::vector<Artifact> run(const std::vector<std::string> & ids,
                              const std::function<std::vector<StagePayload>(const std::vector<size_t> & to_encode)> & encode);

    const uint64_t                                      id_;
    std::mutex                                          mu_;
    std::map<std::string, std::shared_future<Artifact>> inflight_; // by speaker id
};

} // namespace vwedjat
