#include "serve/speech/speaker_sample_store.hpp"

#include "core/speaker_cache.hpp"
#include "serve/api/protocol.hpp"
#include "serve/audio/resampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <random>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace vwedjat::serve {

namespace fs = std::filesystem;

namespace {

constexpr size_t kMaxVoiceText = 4096; // characters (Unicode code points) kept with a voice

// whether `text` is UTF-8 that is kept with a voice
bool is_text(const std::string & text) {
    try {
        nlohmann::json(text).dump(); // it refuses what is not UTF-8
    } catch (const nlohmann::json::exception &) {
        return false;
    }
    return size_t(std::count_if(text.begin(), text.end(), [](char c) { return (uint8_t(c) & 0xC0) != 0x80; })) <= kMaxVoiceText;
}

// also what makes a name safe as part of a file name
bool valid_name(const std::string & name) {
    return !name.empty() && name.size() <= 64 && std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
}

// Removes a file that was not renamed to its place. It is a recording of someone: not to be left behind.
struct RemoveAtExit {
    fs::path path;
    ~RemoveAtExit() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

struct VoiceChanged {}; // the voice was replaced or deleted since it was looked up

// SpeakerReference::id of an uploaded voice
std::string speaker_id(const UploadedVoice & v) { return "voice:" + v.name + "@" + v.version; }

std::string random_version() {
    std::random_device rd;
    char hex[17];
    std::snprintf(hex, sizeof hex, "%08x%08x", unsigned(rd()), unsigned(rd()));
    return hex;
}

} // namespace

Audio decode_reference(const std::string & wav, const char * param) {
    if (wav.size() > kMaxReferenceBytes) {
        throw ProtocolError("the recording has " + std::to_string(wav.size()) + " bytes; the limit is " +
                                std::to_string(kMaxReferenceBytes), param, "invalid_audio");
    }
    Audio audio;
    try {
        audio = decode_wav(wav);
    } catch (const std::exception & e) {
        throw ProtocolError(e.what(), param, "invalid_audio");
    }
    if (audio.sample_rate < 8000 || audio.sample_rate > 192000) {
        throw ProtocolError("the recording is at " + std::to_string(audio.sample_rate) + " Hz; it must be from 8000 to 192000", param,
                            "invalid_audio");
    }
    const double seconds = double(audio.samples.size()) / audio.sample_rate;
    if (seconds < kMinReferenceSeconds || seconds > kMaxReferenceSeconds) {
        char message[96];
        std::snprintf(message, sizeof message, "the recording is %.1f s long; it must be from %g to %g s", seconds,
                      kMinReferenceSeconds, kMaxReferenceSeconds);
        throw ProtocolError(message, param, "invalid_audio");
    }
    if (!std::all_of(audio.samples.begin(), audio.samples.end(), [](float x) { return std::isfinite(x); })) {
        throw ProtocolError("the recording has samples that are not numbers", param, "invalid_audio");
    }
    if (std::all_of(audio.samples.begin(), audio.samples.end(), [](float x) { return std::fabs(x) <= 1e-5f; })) {
        throw ProtocolError("the recording is silent", param, "invalid_audio");
    }
    return audio;
}

SpeakerSampleStore::SpeakerSampleStore(const std::string & dir) : dir_(dir) {
    fs::create_directories(dir_);
    std::vector<fs::path> unfinished; // uploads of a server that stopped
    for (const auto & entry : fs::directory_iterator(dir_)) {
        const fs::path path = entry.path();
        if (path.extension() == ".part" && path.filename().string().rfind("voice-", 0) == 0) unfinished.push_back(path);
        if (path.extension() != ".safetensors") continue;
        try {
            UploadedVoice v = read_voice(path);
            if (!valid_name(v.name) || path.filename() != file(v.name).filename()) {
                throw std::runtime_error("it names another voice, '" + v.name + "'");
            }
            voices_[ascii_lower(v.name)] = std::move(v);
        } catch (const std::exception & e) { // one damaged voice does not stop the server
            std::fprintf(stderr, "warning: skipped the voice %s: %s\n", path.string().c_str(), e.what());
        }
    }
    for (const fs::path & path : unfinished) fs::remove(path);
}

// "voice-" keeps clear of the names Windows reserves (con, nul)
fs::path SpeakerSampleStore::file(const std::string & name) const {
    return dir_ / ("voice-" + ascii_lower(name) + ".safetensors");
}

std::vector<UploadedVoice> SpeakerSampleStore::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<UploadedVoice> out;
    for (const auto & entry : voices_) out.push_back(entry.second);
    return out;
}

SpeakerSampleStore::UploadResult SpeakerSampleStore::upload(const VoiceUpload & upload) {
    if (!valid_name(upload.name) || ascii_lower(upload.name) == "default") {
        throw ProtocolError("'name' must be 1 to 64 letters, digits, '-' and '_', and not 'default'", "name");
    }
    if (upload.consent.empty()) throw ProtocolError("'consent' is required: how the speaker agreed to this use", "consent");
    for (const auto & [param, text] : {std::pair("consent", &upload.consent), std::pair("ref_text", &upload.text)}) {
        if (!is_text(*text)) throw ProtocolError(std::string("'") + param + "' must be up to " + std::to_string(kMaxVoiceText) + " characters of UTF-8", param);
    }
    const Audio audio = decode_reference(upload.wav, "audio_sample");

    UploadedVoice voice;
    voice.name    = upload.name;
    voice.text    = upload.text;
    voice.consent = upload.consent;
    voice.created_at = int64_t(std::time(nullptr));
    voice.version    = random_version();
    voice.file_size  = upload.wav.size();

    // Written aside, then renamed: the voice is there whole or not at all, and the one it
    // replaces until then.
    const std::string  key = ascii_lower(voice.name);
    const RemoveAtExit part{dir_ / ("voice-" + key + "." + voice.version + ".part")};
    write_voice_file(part.path, voice, audio);
    std::lock_guard<std::mutex> lock(mu_);
    const auto old      = voices_.find(key);
    const bool replaced = old != voices_.end();
    if (!replaced && voices_.size() >= kMaxVoices) {
        throw ProtocolError("the server keeps " + std::to_string(kMaxVoices) + " voices, and has them; delete one first", nullptr,
                            "too_many_voices", 409);
    }
    fs::rename(part.path, file(voice.name));
    if (replaced) speaker_artifact_cache().clear_voice(speaker_id(old->second));
    voices_[key] = voice;
    return {voice, replaced};
}

bool SpeakerSampleStore::remove(const std::string & name) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = voices_.find(ascii_lower(name));
    if (it == voices_.end()) return false;
    fs::remove(file(name));
    speaker_artifact_cache().clear_voice(speaker_id(it->second));
    voices_.erase(it);
    return true;
}

std::shared_ptr<const SpeakerReference> SpeakerSampleStore::resolve_reference(const std::string & name, int sample_rate) const {
    ReferenceEncodeService * prepared;
    {
        std::lock_guard<std::mutex> lock(prepared_mu_);
        prepared = &prepared_[sample_rate];
    }
    for (;;) {
        std::string text, id;
        {
            std::lock_guard<std::mutex> lock(mu_);
            const auto it = voices_.find(ascii_lower(name));
            if (it == voices_.end()) return nullptr;
            text = it->second.text;
            id   = speaker_id(it->second);
        }
        try {
            const auto recording = prepared->get_or_encode(id, [&] {
                Audio audio;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    const auto it = voices_.find(ascii_lower(name));
                    if (it == voices_.end() || speaker_id(it->second) != id) throw VoiceChanged{};
                    audio = read_voice_audio(file(name));
                }
                StagePayload payload;
                payload.pcm = resample(audio.samples, audio.sample_rate, sample_rate);
                return payload;
            });
            return std::make_shared<const SpeakerReference>(SpeakerReference{recording->pcm, text, id});
        } catch (const VoiceChanged &) { // the voice as it is now, with its own text
        }
    }
}

} // namespace vwedjat::serve
