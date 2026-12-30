#pragma once

// The voices clients upload (sglang_omni/serve/speech_voices.py; POST /v1/audio/voices): a recording each, kept in
// --voices-dir as <name>.wav and <name>.json, for every model that clones voices.
// Thread-safe. One server per folder. Letter case does not tell two voices apart, as it does
// not on every file system.

#include <vwedjat/proto.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace vwedjat::serve {

constexpr size_t kMaxReferenceBytes  = 10 * 1024 * 1024; // of a recording, as a file
constexpr double kMinReferenceSeconds = 1.0, kMaxReferenceSeconds = 30.0;
constexpr size_t kMaxVoices          = 1000;

// The samples of a recording of a speaker, at `sample_rate`. Throws ProtocolError
// (invalid_audio) naming `param` when it is not one a model can clone from.
std::vector<float> decode_reference(const std::string & wav, int sample_rate, const char * param);

struct UploadedVoice {
    std::string name;
    std::string text;           // what the recording says, if the client said
    std::string consent;        // what the client gave; kept, not checked
    int64_t     created_at = 0; // Unix time
    uint64_t    file_size = 0;  // of the recording
    std::string version;        // new with each upload, so that a name used again is another voice
};

class SpeakerSampleStore {
public:
    // Reads what is in `dir`, which is created if need be. A voice whose files are damaged is
    // skipped, with a warning. Throws std::runtime_error when the folder cannot be used.
    explicit SpeakerSampleStore(const std::string & dir);

    std::vector<UploadedVoice> list() const; // by name

    // Keeps a recording that decode_reference() takes; `created_at`, `file_size` and `version`
    // are set here. Throws ProtocolError: a bad name, or one in use (voice_exists).
    UploadedVoice upload(UploadedVoice voice, const std::string & wav);
    // Deletes the voice and what models computed from it (SpeakerArtifactCache). False: no such voice.
    bool          remove(const std::string & name);

    // the recording for a model of this rate; null when there is no such voice
    std::shared_ptr<const SpeakerReference> resolve_reference(const std::string & name, int sample_rate) const;

private:
    std::filesystem::path file(const std::string & name, const char * extension) const;

    std::filesystem::path                dir_;
    mutable std::mutex                   mu_;
    std::map<std::string, UploadedVoice> voices_; // by name in lower case
};

} // namespace vwedjat::serve
