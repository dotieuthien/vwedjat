#include "core/model_loader.hpp"

#include "core/gguf_loader.hpp"
#include "core/safetensors_loader.hpp"

#include <filesystem>
#include <stdexcept>

namespace vwedjat {

namespace fs = std::filesystem;

const char * to_string(Format format) {
    return format == Format::GGUF ? "gguf" : "safetensors";
}

std::unique_ptr<ModelLoader> ModelLoader::open(const std::string & path) {
    const fs::path p(path);
    if (fs::is_directory(p) || p.extension() == ".safetensors") {
        return std::make_unique<SafetensorsLoader>(path);
    }
    if (p.extension() == ".gguf") {
        return std::make_unique<GgufLoader>(path);
    }
    throw std::runtime_error("unknown model format (expected .gguf, .safetensors or a folder): " + path);
}

namespace {

template <typename T>
T require(const std::optional<T> & value, const char * key) {
    if (!value) {
        throw std::runtime_error(std::string("missing hparam: ") + (key ? key : "(not in this format)"));
    }
    return *value;
}

} // namespace

std::string ModelLoader::get_str(Key key) const {
    const char * k = name_of(key);
    return require(k ? find_str(k) : std::nullopt, k);
}

uint32_t ModelLoader::get_u32(Key key) const {
    const char * k = name_of(key);
    return require(k ? find_u32(k) : std::nullopt, k);
}

float ModelLoader::get_f32(Key key) const {
    const char * k = name_of(key);
    return require(k ? find_f32(k) : std::nullopt, k);
}

bool ModelLoader::get_bool(Key key) const {
    const char * k = name_of(key);
    return require(k ? find_bool(k) : std::nullopt, k);
}

std::vector<std::string> ModelLoader::get_str_array(Key key) const {
    const char * k = name_of(key);
    return require(k ? find_str_array(k) : std::nullopt, k);
}

std::string ModelLoader::get_str(Key key, const std::string & fallback) const {
    const char * k = name_of(key);
    return (k ? find_str(k) : std::nullopt).value_or(fallback);
}

uint32_t ModelLoader::get_u32(Key key, uint32_t fallback) const {
    const char * k = name_of(key);
    return (k ? find_u32(k) : std::nullopt).value_or(fallback);
}

float ModelLoader::get_f32(Key key, float fallback) const {
    const char * k = name_of(key);
    return (k ? find_f32(k) : std::nullopt).value_or(fallback);
}

bool ModelLoader::get_bool(Key key, bool fallback) const {
    const char * k = name_of(key);
    return (k ? find_bool(k) : std::nullopt).value_or(fallback);
}

const TensorInfo * ModelLoader::find_tensor(const std::string & name) const {
    for (const TensorInfo & t : tensors()) {
        if (t.name == name) {
            return &t;
        }
    }
    return nullptr;
}

} // namespace vwedjat
