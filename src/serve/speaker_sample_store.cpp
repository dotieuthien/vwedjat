#include "serve/speaker_sample_store.hpp"

#include "core/speaker_cache.hpp"
#include "serve/protocol.hpp"
#include "serve/resampler.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <utility>

namespace vwedjat::serve {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

// also what makes a name safe as part of a file name
bool valid_name(const std::string & name) {
    return !name.empty() && name.size() <= 64 && std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
}

std::string read_file(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), {}};
}

// whole or not at all: a server that stops while it writes leaves no half file under the name
void write_file(const fs::path & path, const std::string & bytes) {
    fs::path part = path;
    part += ".part";
    {
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), std::streamsize(bytes.size()));
        out.close();
        if (!out) throw std::runtime_error("cannot write " + part.string());
    }
    fs::rename(part, path);
}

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
    for (const auto & entry : fs::directory_iterator(dir_)) {
        if (entry.path().extension() != ".json") continue;
        try {
            UploadedVoice v;
            const json j = json::parse(read_file(entry.path()));
            v.name       = j.at("name").get<std::string>();
            v.text       = j.at("ref_text").get<std::string>();
            v.consent    = j.at("consent").get<std::string>();
            v.created_at = j.at("created_at").get<int64_t>();
            v.version    = j.at("version").get<std::string>();
            if (!valid_name(v.name) || entry.path().filename() != file(v.name, ".json").filename()) {
                throw std::runtime_error("it names another voice, '" + v.name + "'");
            }
            v.file_size = uint64_t(fs::file_size(file(v.name, ".wav"))); // throws when it is missing
            voices_[ascii_lower(v.name)] = std::move(v);
        } catch (const std::exception & e) { // one damaged voice does not stop the server
            std::fprintf(stderr, "warning: skipped the voice %s: %s\n", entry.path().string().c_str(), e.what());
        }
    }
}

// "voice-" keeps clear of the names Windows reserves (con, nul)
fs::path SpeakerSampleStore::file(const std::string & name, const char * extension) const {
    return dir_ / ("voice-" + ascii_lower(name) + extension);
}

std::vector<UploadedVoice> SpeakerSampleStore::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<UploadedVoice> out;
    for (const auto & entry : voices_) out.push_back(entry.second);
    return out;
}

UploadedVoice SpeakerSampleStore::upload(const VoiceUpload & upload) {
    if (!valid_name(upload.name) || ascii_lower(upload.name) == "default") {
        throw ProtocolError("'name' must be 1 to 64 letters, digits, '-' and '_', and not 'default'", "name");
    }
    if (upload.consent.empty()) throw ProtocolError("'consent' is required: how the speaker agreed to this use", "consent");
    for (const auto & [param, text] : {std::pair("consent", &upload.consent), std::pair("ref_text", &upload.text)}) {
        if (!is_text(*text)) throw ProtocolError(std::string("'") + param + "' must be up to 4096 characters of UTF-8", param);
    }
    decode_reference(upload.wav, "audio_sample"); // refused now rather than when it is used

    UploadedVoice voice;
    voice.name    = upload.name;
    voice.text    = upload.text;
    voice.consent = upload.consent;
    std::lock_guard<std::mutex> lock(mu_);
    if (voices_.count(ascii_lower(voice.name))) {
        throw ProtocolError("there is a voice '" + voices_[ascii_lower(voice.name)].name + "' already", "name", "voice_exists", 409);
    }
    if (voices_.size() >= kMaxVoices) {
        throw ProtocolError("the server keeps " + std::to_string(kMaxVoices) + " voices, and has them; delete one first", nullptr,
                            "too_many_voices", 409);
    }
    voice.created_at = int64_t(std::time(nullptr));
    voice.version    = random_version();
    voice.file_size  = upload.wav.size();
    // the .json last: it is what makes the voice exist
    write_file(file(voice.name, ".wav"), upload.wav);
    write_file(file(voice.name, ".json"), json{{"name", voice.name}, {"ref_text", voice.text}, {"consent", voice.consent},
                                               {"created_at", voice.created_at}, {"version", voice.version}}.dump(2));
    voices_[ascii_lower(voice.name)] = voice;
    return voice;
}

bool SpeakerSampleStore::remove(const std::string & name) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = voices_.find(ascii_lower(name));
    if (it == voices_.end()) return false;
    fs::remove(file(name, ".json"));
    fs::remove(file(name, ".wav"));
    speaker_artifact_cache().clear_voice(speaker_id(it->second));
    voices_.erase(it);
    return true;
}

std::shared_ptr<const SpeakerReference> SpeakerSampleStore::resolve_reference(const std::string & name, int sample_rate) const {
    std::string text, id;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = voices_.find(ascii_lower(name));
        if (it == voices_.end()) return nullptr;
        text = it->second.text;
        id   = speaker_id(it->second);
    }
    ReferenceEncodeService * prepared;
    {
        std::lock_guard<std::mutex> lock(prepared_mu_);
        prepared = &prepared_[sample_rate];
    }
    const auto recording = prepared->get_or_encode(id, [&] {
        std::string wav;
        {
            std::lock_guard<std::mutex> lock(mu_);
            const auto it = voices_.find(ascii_lower(name));
            if (it == voices_.end() || speaker_id(it->second) != id) {
                throw ProtocolError("the voice '" + name + "' was deleted", "voice", "voice_not_found");
            }
            wav = read_file(file(name, ".wav"));
        }
        const Audio audio = decode_reference(wav, "voice");
        StagePayload payload;
        payload.pcm = resample(audio.samples, audio.sample_rate, sample_rate);
        return payload;
    });
    return std::make_shared<const SpeakerReference>(SpeakerReference{recording->pcm, text, id});
}

} // namespace vwedjat::serve
