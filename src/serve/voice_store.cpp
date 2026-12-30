#include "serve/voice_store.hpp"

#include "serve/audio.hpp"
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

namespace vwedjat::serve {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

std::string lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return s;
}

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

std::string random_version() {
    std::random_device rd;
    char hex[17];
    std::snprintf(hex, sizeof hex, "%08x%08x", unsigned(rd()), unsigned(rd()));
    return hex;
}

} // namespace

std::vector<float> decode_reference(const std::string & wav, int sample_rate, const char * param) {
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
    return resample(audio.samples, audio.sample_rate, sample_rate);
}

VoiceStore::VoiceStore(const std::string & dir) : dir_(dir) {
    fs::create_directories(dir_);
    for (const auto & entry : fs::directory_iterator(dir_)) {
        if (entry.path().extension() != ".json") continue;
        UploadedVoice v;
        try {
            const json j = json::parse(read_file(entry.path()));
            v.name       = j.at("name").get<std::string>();
            v.text       = j.at("ref_text").get<std::string>();
            v.consent    = j.at("consent").get<std::string>();
            v.created_at = j.at("created_at").get<int64_t>();
            v.version    = j.at("version").get<std::string>();
        } catch (const json::exception & e) {
            throw std::runtime_error(entry.path().string() + ": not a voice: " + e.what());
        }
        if (!valid_name(v.name) || entry.path().filename() != file(v.name, ".json").filename()) {
            throw std::runtime_error(entry.path().string() + ": it names the voice '" + v.name + "'");
        }
        if (!fs::exists(file(v.name, ".wav"))) {
            throw std::runtime_error(entry.path().string() + ": its recording " + file(v.name, ".wav").string() + " is missing");
        }
        voices_[lower(v.name)] = std::move(v);
    }
}

// "voice-" keeps clear of the names Windows reserves (con, nul)
fs::path VoiceStore::file(const std::string & name, const char * extension) const {
    return dir_ / ("voice-" + lower(name) + extension);
}

std::vector<std::string> VoiceStore::names() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> out;
    for (const auto & entry : voices_) out.push_back(entry.second.name);
    return out;
}

UploadedVoice VoiceStore::add(UploadedVoice voice, const std::string & wav) {
    if (!valid_name(voice.name) || lower(voice.name) == "default") {
        throw ProtocolError("'name' must be 1 to 64 letters, digits, '-' and '_', and not 'default'", "name");
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (voices_.count(lower(voice.name))) {
        throw ProtocolError("there is a voice '" + voices_[lower(voice.name)].name + "' already", "name", "voice_exists", 409);
    }
    if (voices_.size() >= kMaxVoices) {
        throw ProtocolError("the server keeps " + std::to_string(kMaxVoices) + " voices, and has them; delete one first", nullptr,
                            "too_many_voices", 409);
    }
    voice.created_at = int64_t(std::time(nullptr));
    voice.version    = random_version();
    // the .json last: it is what makes the voice exist
    write_file(file(voice.name, ".wav"), wav);
    write_file(file(voice.name, ".json"), json{{"name", voice.name}, {"ref_text", voice.text}, {"consent", voice.consent},
                                               {"created_at", voice.created_at}, {"version", voice.version}}.dump(2));
    voices_[lower(voice.name)] = voice;
    return voice;
}

bool VoiceStore::remove(const std::string & name) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = voices_.find(lower(name));
    if (it == voices_.end() || it->second.name != name) return false;
    fs::remove(file(name, ".json"));
    fs::remove(file(name, ".wav"));
    voices_.erase(it);
    return true;
}

std::shared_ptr<const SpeakerReference> VoiceStore::load(const std::string & name, int sample_rate) const {
    std::string wav, text, id;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = voices_.find(lower(name));
        if (it == voices_.end() || it->second.name != name) return nullptr;
        text = it->second.text;
        id   = name + "@" + it->second.version;
        wav  = read_file(file(name, ".wav"));
    }
    return std::make_shared<const SpeakerReference>(SpeakerReference{decode_reference(wav, sample_rate, "voice"), text, id});
}

} // namespace vwedjat::serve
