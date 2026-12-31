#pragma once

// Reads a dump case of the reference implementation: a folder with a manifest.json that
// lists tensors (name, dtype "f32" or "i64", shape outermost first, file) and one raw
// little-endian file a tensor. docs/development.md says how the cases are made.

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct DumpCase {
    // <s> in the LLM's tokenizer: the text token that starts a turn of the agent
    static constexpr int64_t kBosId = 1;

    explicit DumpCase(const std::filesystem::path & dir) : dir_(dir) {
        const std::filesystem::path file = dir / "manifest.json";
        std::ifstream in(file);
        if (!in) throw std::runtime_error(file.string() + ": cannot open");
        nlohmann::json doc;
        try {
            doc = nlohmann::json::parse(in);
            prompt_len         = doc.at("prompt_len").get<int64_t>();
            positions          = doc.at("positions").get<int64_t>();
            force_bos_position = doc.value("force_bos_position", int64_t(-1));
            wav                = doc.value("wav", std::string());
            from_case          = doc.value("from_case", std::string());
            rnnt_text          = doc.value("rnnt_text", std::string());
            const auto settings = doc.find("settings");
            if (settings != doc.end() && settings->contains("speech_generation")) {
                const nlohmann::json & generation = settings->at("speech_generation");
                guidance_scale = generation.at("guidance_scale").get<double>();
                noise_scale    = generation.at("noise_scale").get<double>();
                // the reference keeps the k most likely for an integer, the top p for a float
                const nlohmann::json & top = generation.at("top_p_or_k");
                if (top.is_number_integer()) top_k = top.get<int>();
                else top_p = top.get<double>();
            }
            for (const auto & t : doc.at("tensors")) {
                Tensor tensor;
                tensor.dtype = t.at("dtype").get<std::string>();
                tensor.shape = t.at("shape").get<std::vector<int64_t>>();
                tensor.file  = t.at("file").get<std::string>();
                tensors_[t.at("name").get<std::string>()] = tensor;
            }
        } catch (const nlohmann::json::exception & e) {
            throw std::runtime_error(file.string() + ": " + e.what());
        }
    }

    std::vector<float>   f32(const std::string & name) const { return read<float>(name, "f32"); }
    std::vector<int64_t> i64(const std::string & name) const { return read<int64_t>(name, "i64"); }
    // outermost first, as the manifest has it
    std::vector<int64_t> shape(const std::string & name) const { return find(name).shape; }
    bool                 has(const std::string & name) const { return tensors_.count(name) != 0; }

    int64_t     prompt_len = 0, positions = 0;
    int64_t     force_bos_position = -1; // as the manifest has it; see forced_bos()
    std::string wav;                     // the input's path; empty in a case of the speech generator alone
    std::string from_case;               // such a case: whose text tokens it has
    std::string rnnt_text;               // the user's words as the reference's decoder wrote them
    // how the case's speech generator drew its latents: top_k when positive, else top_p
    double      guidance_scale = 0, noise_scale = 0, top_p = 0;
    int         top_k = 0;

    // The position whose text input was BOS instead of the token before: force_bos_position
    // when no BOS is among text_tokens before it, else -1 (the reference starts a turn from
    // outside only for an agent that has not started one itself).
    int64_t forced_bos() const {
        if (force_bos_position < 0) return -1;
        const std::vector<int64_t> tokens = i64("text_tokens");
        for (int64_t i = 0; i < force_bos_position && i < int64_t(tokens.size()); ++i) {
            if (tokens[size_t(i)] == kBosId) return -1;
        }
        return force_bos_position;
    }

private:
    struct Tensor {
        std::string          dtype, file;
        std::vector<int64_t> shape;
    };

    const Tensor & find(const std::string & name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error((dir_ / "manifest.json").string() + ": no tensor " + name);
        return it->second;
    }

    template <class T>
    std::vector<T> read(const std::string & name, const char * dtype) const {
        const Tensor &              t    = find(name);
        const std::filesystem::path file = dir_ / t.file;
        if (t.dtype != dtype) throw std::runtime_error(file.string() + ": tensor " + name + " is " + t.dtype + ", not " + dtype);
        size_t n = 1;
        for (const int64_t extent : t.shape) n *= size_t(extent);
        std::vector<T> out(n);
        std::ifstream  in(file, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error(file.string() + ": cannot open");
        const std::streamoff bytes = in.tellg();
        if (bytes != std::streamoff(n * sizeof(T))) {
            throw std::runtime_error(file.string() + ": " + std::to_string(bytes) + " bytes, its shape needs " + std::to_string(n * sizeof(T)));
        }
        in.seekg(0);
        in.read(reinterpret_cast<char *>(out.data()), std::streamsize(n * sizeof(T)));
        return out;
    }

    std::filesystem::path         dir_;
    std::map<std::string, Tensor> tensors_;
};

// Writes samples in [-1, 1] as a mono 16-bit PCM WAV file.
inline void write_wav_mono(const std::filesystem::path & wav, const std::vector<float> & samples, uint32_t rate) {
    std::string bytes;
    auto u16 = [&](uint32_t v) {
        bytes.push_back(char(v & 0xff));
        bytes.push_back(char((v >> 8) & 0xff));
    };
    auto u32 = [&](uint32_t v) {
        u16(v & 0xffff);
        u16(v >> 16);
    };
    const uint32_t data = uint32_t(samples.size() * 2);
    bytes += "RIFF";
    u32(36 + data);
    bytes += "WAVEfmt ";
    u32(16);
    u16(1); // PCM
    u16(1); // mono
    u32(rate);
    u32(rate * 2);
    u16(2);
    u16(16);
    bytes += "data";
    u32(data);
    for (const float x : samples) u16(uint32_t(int32_t(std::lround(std::max(-1.0f, std::min(1.0f, x)) * 32767.0f))) & 0xffff);
    std::ofstream out(wav, std::ios::binary);
    if (!out.write(bytes.data(), std::streamsize(bytes.size()))) throw std::runtime_error(wav.string() + ": cannot write");
}

// The samples of a mono 16-bit PCM WAV file, scaled to [-1, 1).
inline std::vector<float> read_wav_mono(const std::filesystem::path & wav, uint32_t expect_rate) {
    std::ifstream in(wav, std::ios::binary);
    if (!in) throw std::runtime_error(wav.string() + ": cannot open");
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto u16 = [&](size_t at) { return uint32_t(uint8_t(bytes[at])) | uint32_t(uint8_t(bytes[at + 1])) << 8; };
    auto u32 = [&](size_t at) { return u16(at) | u16(at + 2) << 16; };
    if (bytes.size() < 12 || bytes.compare(0, 4, "RIFF") != 0 || bytes.compare(8, 4, "WAVE") != 0) {
        throw std::runtime_error(wav.string() + ": not a WAV file");
    }
    bool               described = false;
    std::vector<float> out;
    for (size_t at = 12; at + 8 <= bytes.size();) {
        const std::string id   = bytes.substr(at, 4);
        const size_t      size = u32(at + 4), body = at + 8;
        if (body + size > bytes.size()) throw std::runtime_error(wav.string() + ": chunk " + id + " runs past the end of the file");
        if (id == "fmt ") {
            if (size < 16) throw std::runtime_error(wav.string() + ": a fmt chunk of " + std::to_string(size) + " bytes");
            const uint32_t format = u16(body), channels = u16(body + 2), rate = u32(body + 4), bits = u16(body + 14);
            if (format != 1 || channels != 1 || bits != 16 || rate != expect_rate) {
                throw std::runtime_error(wav.string() + ": format " + std::to_string(format) + ", " + std::to_string(channels) +
                                         " channels, " + std::to_string(bits) + " bits, " + std::to_string(rate) +
                                         " Hz; expected PCM (1), 1 channel, 16 bits, " + std::to_string(expect_rate) + " Hz");
            }
            described = true;
        } else if (id == "data") {
            if (!described) throw std::runtime_error(wav.string() + ": data before fmt");
            out.resize(size / 2);
            for (size_t i = 0; i < out.size(); ++i) out[i] = float(int16_t(u16(body + 2 * i))) / 32768.0f;
            return out;
        }
        at = body + size + (size & 1); // chunks are padded to an even size
    }
    throw std::runtime_error(wav.string() + ": no data chunk");
}
