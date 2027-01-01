#pragma once

// The voices clients upload (sglang_omni/serve/speech_voices.py; POST /v1/audio/voices): a recording each, kept in
// --voices-dir (voice_file.hpp), for every model that clones voices.
// Thread-safe. One server per folder. Letter case does not tell two voices apart, as it does
// not on every file system.

#include <vwedjat/proto.hpp>

#include "core/reference_encoder.hpp"
#include "serve/audio/audio.hpp"
#include "serve/speech/voice_file.hpp"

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

// A recording of a speaker, at the rate it has. Throws ProtocolError (invalid_audio) naming
// `param` when it is not one a model can clone from.
Audio decode_reference(const std::string & wav, const char * param);

// what a client uploads
struct VoiceUpload {
    std::string name;
    std::string consent; // how the speaker agreed to this use; required, kept, not checked
    std::string text;    // what the recording says; may be empty
    std::string wav;
};

class SpeakerSampleStore {
public:
    // Reads what is in `dir`, which is created if need be. A voice whose files are damaged is
    // skipped, with a warning. Throws std::runtime_error when the folder cannot be used.
    explicit SpeakerSampleStore(const std::string & dir);

    std::vector<UploadedVoice> list() const; // by name

    struct UploadResult {
        UploadedVoice voice;
        bool          replaced; // there was one of this name
    };
    // Checks and keeps a voice, in place of the one of the same name if there is one: what models
    // computed from that is dropped, and a request that has it goes on with it. Throws
    // ProtocolError when a field or the recording is not valid, or there are too many voices.
    // TODO: a speaker embedding in place of a recording, once a model takes one
    UploadResult upload(const VoiceUpload & upload);
    // Deletes the voice and what models computed from it (ReferenceEncodeService). False: no such voice.
    bool          remove(const std::string & name);

    // The recording for a model of this rate, prepared once for each rate.
    // Null: no such voice.
    std::shared_ptr<const SpeakerReference> resolve_reference(const std::string & name, int sample_rate) const;

private:
    std::filesystem::path file(const std::string & name) const;

    std::filesystem::path                dir_;
    mutable std::mutex                   mu_; // of the files and `voices_`
    std::map<std::string, UploadedVoice> voices_; // by name in lower case

    mutable std::mutex                            prepared_mu_; // of the map: its entries stay where they are
    mutable std::map<int, ReferenceEncodeService> prepared_;    // the recordings as pcm, by sample rate
};

} // namespace vwedjat::serve
