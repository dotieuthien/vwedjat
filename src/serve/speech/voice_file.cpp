#include "serve/speech/voice_file.hpp"

#include "core/safetensors_loader.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <stdexcept>

namespace vwedjat::serve {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

struct Header {
    json     metadata;
    size_t   n_samples;
    int      sample_rate;
    uint64_t data_start;
};

// checks all that can be without reading the samples
Header read_header(std::ifstream & in, const fs::path & path) {
    const SafetensorsHeader file = read_safetensors_header(in, path.string());
    const json &   audio = file.tensors.at("audio");
    const json &   shape = audio.at("shape");
    const uint64_t bytes = uint64_t(fs::file_size(path)) - file.data_start;
    const uint64_t n     = shape.at(0).get<uint64_t>();
    if (audio.at("dtype") != "F32" || shape.size() != 1 || n == 0 || bytes % sizeof(float) != 0 || n != bytes / sizeof(float) ||
        audio.at("data_offsets") != json({0, bytes})) {
        throw std::runtime_error("its 'audio' is not the samples of a recording, or not all of them");
    }
    Header h{file.tensors.at("__metadata__"), size_t(n), 0, file.data_start};
    h.sample_rate = std::stoi(h.metadata.at("sample_rate").get<std::string>());
    if (h.sample_rate <= 0) throw std::runtime_error("its sample rate is " + std::to_string(h.sample_rate));
    return h;
}

} // namespace

void write_voice_file(const fs::path & path, const UploadedVoice & voice, const Audio & audio) {
    const uint64_t bytes = audio.samples.size() * sizeof(float);
    json metadata = { // safetensors has only text here
        {"name", voice.name}, {"consent", voice.consent}, {"created_at", std::to_string(voice.created_at)},
        {"file_size", std::to_string(voice.file_size)}, {"sample_rate", std::to_string(audio.sample_rate)}, {"version", voice.version},
    };
    if (!voice.text.empty()) metadata["ref_text"] = voice.text;
    std::string header = json{{"__metadata__", metadata},
                              {"audio", {{"dtype", "F32"}, {"shape", {audio.samples.size()}}, {"data_offsets", {0, bytes}}}}}.dump();
    header.resize((header.size() + 7) / 8 * 8, ' '); // so that the samples are aligned

    std::string size;
    for (int i = 0; i < 8; ++i) size.push_back(char((uint64_t(header.size()) >> (i * 8)) & 0xff));
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << size << header;
    out.write(reinterpret_cast<const char *>(audio.samples.data()), std::streamsize(bytes));
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

UploadedVoice read_voice(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    const json m = read_header(in, path).metadata;
    UploadedVoice v;
    v.name       = m.at("name").get<std::string>();
    v.text       = m.value("ref_text", "");
    v.consent    = m.at("consent").get<std::string>();
    v.created_at = std::stoll(m.at("created_at").get<std::string>());
    v.file_size  = std::stoull(m.at("file_size").get<std::string>());
    v.version    = m.at("version").get<std::string>();
    return v;
}

Audio read_voice_audio(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    const Header h = read_header(in, path);
    Audio audio;
    audio.sample_rate = h.sample_rate;
    audio.samples.resize(h.n_samples);
    in.seekg(std::streamoff(h.data_start));
    if (!in.read(reinterpret_cast<char *>(audio.samples.data()), std::streamsize(h.n_samples * sizeof(float)))) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return audio;
}

} // namespace vwedjat::serve
