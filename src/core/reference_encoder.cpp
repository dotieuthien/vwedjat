#include "core/reference_encoder.hpp"

#include "core/speaker_cache.hpp"

#include <atomic>
#include <exception>
#include <stdexcept>
#include <utility>

namespace vwedjat {
namespace {

uint64_t next_service() {
    speaker_artifact_cache(); // made before the first service, so it outlives them all
    static std::atomic<uint64_t> n{0};
    return ++n;
}

} // namespace

ReferenceEncodeService::ReferenceEncodeService() : id_(next_service()) {}
ReferenceEncodeService::~ReferenceEncodeService() { speaker_artifact_cache().clear_service(id_); }

std::vector<ReferenceEncodeService::Artifact> ReferenceEncodeService::get_or_encode(
    const Speakers & speakers, const std::function<std::vector<StagePayload>(const Speakers & recordings)> & encode) {
    Speakers given;
    std::vector<std::string> ids;
    for (const SpeakerReference * speaker : speakers) {
        if (!speaker) continue;
        given.push_back(speaker);
        ids.push_back(speaker->id);
    }
    std::vector<Artifact> artifacts = run(ids, [&](const std::vector<size_t> & to_encode) {
        Speakers recordings;
        for (const size_t i : to_encode) recordings.push_back(given[i]);
        return encode(recordings);
    });
    std::vector<Artifact> out;
    size_t next = 0;
    for (const SpeakerReference * speaker : speakers) out.push_back(speaker ? std::move(artifacts[next++]) : nullptr);
    return out;
}

ReferenceEncodeService::Artifact ReferenceEncodeService::get_or_encode(const std::string & speaker_id,
                                                                       const std::function<StagePayload()> & encode) {
    return run({speaker_id}, [&](const std::vector<size_t> &) {
        std::vector<StagePayload> one;
        one.push_back(encode());
        return one;
    }).front();
}

std::vector<ReferenceEncodeService::Artifact> ReferenceEncodeService::run(
    const std::vector<std::string> & ids, const std::function<std::vector<StagePayload>(const std::vector<size_t> & to_encode)> & encode) {
    SpeakerArtifactCache & cache = speaker_artifact_cache();
    std::vector<Artifact> out(ids.size());
    std::vector<size_t>   to_encode;                                        // indices of `ids`, by this call
    std::vector<std::promise<Artifact>> promises;                           // of `to_encode`
    std::vector<std::pair<size_t, std::shared_future<Artifact>>> awaited;   // another call does, or an entry before
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (!ids[i].empty()) {
                if ((out[i] = cache.get({id_, ids[i]}))) continue;
                const auto found = inflight_.find(ids[i]);
                if (found != inflight_.end()) {
                    awaited.emplace_back(i, found->second);
                    continue;
                }
            }
            to_encode.push_back(i);
            promises.emplace_back();
            if (!ids[i].empty()) inflight_[ids[i]] = promises.back().get_future().share();
        }
    }
    const auto forget = [&] { // they are in the cache, or failed
        std::lock_guard<std::mutex> lock(mu_);
        for (const size_t i : to_encode) inflight_.erase(ids[i]);
    };
    // its own before it waits: two calls that need each other's both go on
    if (!to_encode.empty()) {
        try {
            std::vector<StagePayload> payloads = encode(to_encode);
            if (payloads.size() != to_encode.size()) {
                throw std::logic_error("reference encoder: " + std::to_string(payloads.size()) + " artifacts for " +
                                       std::to_string(to_encode.size()) + " recordings");
            }
            for (size_t k = 0; k < to_encode.size(); ++k) {
                out[to_encode[k]] = std::make_shared<const StagePayload>(std::move(payloads[k]));
                cache.put({id_, ids[to_encode[k]]}, out[to_encode[k]]);
            }
        } catch (...) {
            forget();
            for (auto & promise : promises) promise.set_exception(std::current_exception());
            throw;
        }
        forget();
        for (size_t k = 0; k < to_encode.size(); ++k) promises[k].set_value(out[to_encode[k]]);
    }
    for (const auto & [i, artifact] : awaited) out[i] = artifact.get();
    return out;
}

} // namespace vwedjat
