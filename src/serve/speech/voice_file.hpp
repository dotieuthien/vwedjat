#pragma once

// An uploaded voice on disk: one .safetensors file, the samples in the tensor "audio" and the
// rest in the header's metadata, under sglang-omni's names (sglang_omni/serve/speech_voices.py).
// In one file, a recording and what is known of it (whose consent, what it says) come and go together.

#include "serve/audio/audio.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

namespace vwedjat::serve {

struct UploadedVoice {
    std::string name;
    std::string text;           // what the recording says, if the client said
    std::string consent;        // what the client gave; kept, not checked
    int64_t     created_at = 0; // Unix time
    uint64_t    file_size = 0;  // of the recording as it was uploaded
    std::string version;        // new with each upload, so that a name used again is another voice
};

// The samples are kept at the rate they have: models take different ones.
// All throw std::runtime_error (or another std::exception) when the file cannot be written, or is damaged.
void          write_voice_file(const std::filesystem::path & path, const UploadedVoice & voice, const Audio & audio);
UploadedVoice read_voice(const std::filesystem::path & path); // reads the header only
Audio         read_voice_audio(const std::filesystem::path & path);

} // namespace vwedjat::serve
