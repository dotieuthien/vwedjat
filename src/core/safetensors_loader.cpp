#include "core/safetensors_loader.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace vwedjat {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

// safetensors dtype -> ggml type; GGML_TYPE_COUNT when ggml has none
ggml_type to_ggml_type(const std::string & dtype) {
    if (dtype == "F32")  return GGML_TYPE_F32;
    if (dtype == "F16")  return GGML_TYPE_F16;
    if (dtype == "BF16") return GGML_TYPE_BF16;
    if (dtype == "I32")  return GGML_TYPE_I32;
    if (dtype == "I16")  return GGML_TYPE_I16;
    if (dtype == "I8")   return GGML_TYPE_I8;
    return GGML_TYPE_COUNT;
}

} // namespace

SafetensorsLoader::SafetensorsLoader(const std::string & path) : path_(path) {
    const fs::path dir = fs::is_directory(path) ? fs::path(path) : fs::path(path).parent_path();

    std::ifstream config(dir / "config.json");
    if (!config) {
        throw std::runtime_error("missing config.json in " + dir.string());
    }
    config_ = json::parse(config);

    // a single file, or every shard in the folder
    std::vector<fs::path> files;
    if (fs::is_directory(path)) {
        for (const auto & entry : fs::directory_iterator(dir)) {
            if (entry.path().extension() == ".safetensors") {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(path);
    }
    if (files.empty()) {
        throw std::runtime_error("no .safetensors file in " + dir.string());
    }
    for (const auto & file : files) {
        read_header(file.string());
    }
}

// layout: u64 little-endian header size, JSON header, tensor data
void SafetensorsLoader::read_header(const std::string & file) {
    std::ifstream in(file, std::ios::binary);
    unsigned char size_bytes[8] = {};
    if (!in.read(reinterpret_cast<char *>(size_bytes), 8)) {
        throw std::runtime_error("cannot read safetensors file: " + file);
    }
    uint64_t header_size = 0;
    for (int i = 7; i >= 0; --i) {
        header_size = (header_size << 8) | size_bytes[i];
    }
    if (header_size > (uint64_t(100) << 20)) {
        throw std::runtime_error("safetensors header too large: " + file);
    }
    std::string header(header_size, '\0');
    if (!in.read(header.data(), std::streamsize(header_size))) {
        throw std::runtime_error("truncated safetensors header: " + file);
    }

    const json tensors = json::parse(header);
    for (const auto & [name, desc] : tensors.items()) {
        if (name == "__metadata__") {
            continue;
        }
        const auto begin = desc.at("data_offsets").at(0).get<uint64_t>();
        const auto end   = desc.at("data_offsets").at(1).get<uint64_t>();
        TensorInfo info;
        info.name   = name;
        info.dtype  = desc.at("dtype").get<std::string>();
        info.type   = to_ggml_type(info.dtype);
        // safetensors lists the outermost dimension first; ggml the innermost.
        // Reversing the shape is all it takes: the row-major bytes are already
        // laid out the way ggml expects.
        info.shape  = desc.at("shape").get<std::vector<int64_t>>();
        std::reverse(info.shape.begin(), info.shape.end());
        info.file   = file;
        info.offset = 8 + header_size + begin;
        info.size   = end - begin;
        tensors_.push_back(std::move(info));
    }
}

const json * SafetensorsLoader::lookup(const std::string & key) const {
    const json * node = &config_;
    size_t start = 0;
    while (start <= key.size()) {
        const size_t dot = std::min(key.find('.', start), key.size());
        const std::string part = key.substr(start, dot - start);
        if (node->is_object() && node->contains(part)) {
            node = &(*node)[part];
        } else if (node->is_array() && !part.empty() && std::all_of(part.begin(), part.end(), [](char c) { return c >= '0' && c <= '9'; }) &&
                   std::stoul(part) < node->size()) {
            node = &(*node)[std::stoul(part)];
        } else {
            return nullptr;
        }
        start = dot + 1;
    }
    return node;
}

namespace {

[[noreturn]] void wrong_type(const std::string & key, const char * expected) {
    throw std::runtime_error("config.json key " + key + " is not " + expected);
}

} // namespace

std::optional<std::string> SafetensorsLoader::find_str(const std::string & key) const {
    const json * v = lookup(key);
    if (!v) return std::nullopt;
    if (!v->is_string()) wrong_type(key, "a string");
    return v->get<std::string>();
}

std::optional<uint32_t> SafetensorsLoader::find_u32(const std::string & key) const {
    const json * v = lookup(key);
    if (!v) return std::nullopt;
    if (!v->is_number_integer() || v->get<int64_t>() < 0) wrong_type(key, "an unsigned integer");
    return v->get<uint32_t>();
}

std::optional<float> SafetensorsLoader::find_f32(const std::string & key) const {
    const json * v = lookup(key);
    if (!v) return std::nullopt;
    if (!v->is_number()) wrong_type(key, "a number");
    return v->get<float>();
}

std::optional<bool> SafetensorsLoader::find_bool(const std::string & key) const {
    const json * v = lookup(key);
    if (!v) return std::nullopt;
    if (!v->is_boolean()) wrong_type(key, "a boolean");
    return v->get<bool>();
}

std::optional<std::vector<std::string>> SafetensorsLoader::find_str_array(const std::string & key) const {
    const json * v = lookup(key);
    if (!v) return std::nullopt;
    if (!v->is_array()) wrong_type(key, "an array of strings");
    std::vector<std::string> out;
    for (const json & item : *v) {
        if (!item.is_string()) wrong_type(key, "an array of strings");
        out.push_back(item.get<std::string>());
    }
    return out;
}

} // namespace vwedjat
