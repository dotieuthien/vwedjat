#include "core/gguf_loader.hpp"

#include <ggml.h>
#include <gguf.h>

#include <stdexcept>

namespace vwedjat {

GgufLoader::GgufLoader(const std::string & path) : path_(path) {
    const gguf_init_params params = {/*no_alloc =*/ true, /*ctx =*/ &meta_};
    gguf_ = gguf_init_from_file(path.c_str(), params);
    if (!gguf_) {
        throw std::runtime_error("cannot read GGUF file: " + path);
    }

    const size_t data_offset = gguf_get_data_offset(gguf_);
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_); ++i) {
        const char *         name = gguf_get_tensor_name(gguf_, i);
        const ggml_tensor *  t    = ggml_get_tensor(meta_, name);
        TensorInfo info;
        info.name   = name;
        info.type   = gguf_get_tensor_type(gguf_, i);
        info.dtype  = ggml_type_name(info.type);
        info.shape.assign(t->ne, t->ne + ggml_n_dims(t)); // GGUF is already in ggml order
        info.file   = path;
        info.offset = data_offset + gguf_get_tensor_offset(gguf_, i);
        info.size   = gguf_get_tensor_size(gguf_, i);
        tensors_.push_back(std::move(info));
    }
}

GgufLoader::~GgufLoader() {
    gguf_free(gguf_);
    if (meta_) {
        ggml_free(meta_);
    }
}

namespace {

// -1 when missing; throws when the type differs
int64_t find_typed(const gguf_context * ctx, const std::string & key, gguf_type type) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id >= 0 && gguf_get_kv_type(ctx, id) != type) {
        throw std::runtime_error("GGUF key " + key + " has type " + gguf_type_name(gguf_get_kv_type(ctx, id)) +
                                 ", expected " + gguf_type_name(type));
    }
    return id;
}

} // namespace

std::optional<std::string> GgufLoader::find_str(const std::string & key) const {
    const int64_t id = find_typed(gguf_, key, GGUF_TYPE_STRING);
    if (id < 0) return std::nullopt;
    return std::string(gguf_get_val_str(gguf_, id));
}

std::optional<uint32_t> GgufLoader::find_u32(const std::string & key) const {
    const int64_t id = find_typed(gguf_, key, GGUF_TYPE_UINT32);
    if (id < 0) return std::nullopt;
    return gguf_get_val_u32(gguf_, id);
}

std::optional<float> GgufLoader::find_f32(const std::string & key) const {
    const int64_t id = find_typed(gguf_, key, GGUF_TYPE_FLOAT32);
    if (id < 0) return std::nullopt;
    return gguf_get_val_f32(gguf_, id);
}

std::optional<bool> GgufLoader::find_bool(const std::string & key) const {
    const int64_t id = find_typed(gguf_, key, GGUF_TYPE_BOOL);
    if (id < 0) return std::nullopt;
    return gguf_get_val_bool(gguf_, id);
}

std::optional<std::vector<std::string>> GgufLoader::find_str_array(const std::string & key) const {
    const int64_t id = find_typed(gguf_, key, GGUF_TYPE_ARRAY);
    if (id < 0) return std::nullopt;
    if (gguf_get_arr_type(gguf_, id) != GGUF_TYPE_STRING) {
        throw std::runtime_error("GGUF key " + key + " is an array of " +
                                 gguf_type_name(gguf_get_arr_type(gguf_, id)) + ", expected strings");
    }
    std::vector<std::string> out(gguf_get_arr_n(gguf_, id));
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = gguf_get_arr_str(gguf_, id, i);
    }
    return out;
}

std::optional<std::vector<int64_t>> GgufLoader::find_int_array(const std::string & key) const {
    const int64_t id = find_typed(gguf_, key, GGUF_TYPE_ARRAY);
    if (id < 0) return std::nullopt;
    const gguf_type type = gguf_get_arr_type(gguf_, id);
    const void *    data = type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(gguf_, id);
    std::vector<int64_t> out(gguf_get_arr_n(gguf_, id));
    for (size_t i = 0; i < out.size(); ++i) {
        switch (type) {
            case GGUF_TYPE_INT8:   out[i] = static_cast<const int8_t *>(data)[i]; break;
            case GGUF_TYPE_UINT8:  out[i] = static_cast<const uint8_t *>(data)[i]; break;
            case GGUF_TYPE_INT16:  out[i] = static_cast<const int16_t *>(data)[i]; break;
            case GGUF_TYPE_UINT16: out[i] = static_cast<const uint16_t *>(data)[i]; break;
            case GGUF_TYPE_INT32:  out[i] = static_cast<const int32_t *>(data)[i]; break;
            case GGUF_TYPE_UINT32: out[i] = static_cast<const uint32_t *>(data)[i]; break;
            case GGUF_TYPE_INT64:  out[i] = static_cast<const int64_t *>(data)[i]; break;
            default:
                throw std::runtime_error("GGUF key " + key + " is an array of " + gguf_type_name(type) + ", expected integers");
        }
    }
    return out;
}

// GGUF has no map type: an array of "key:value" strings, split at the last ':'
std::optional<std::vector<std::pair<std::string, int64_t>>> GgufLoader::find_str_int_map(const std::string & key) const {
    const auto entries = find_str_array(key);
    if (!entries) return std::nullopt;
    std::vector<std::pair<std::string, int64_t>> out;
    for (const std::string & entry : *entries) {
        const size_t colon = entry.rfind(':');
        size_t used = 0;
        int64_t value = 0;
        try {
            if (colon != std::string::npos) value = std::stoll(entry.substr(colon + 1), &used);
        } catch (const std::exception &) {
        }
        if (colon == std::string::npos || colon + 1 + used != entry.size() || used == 0) {
            throw std::runtime_error(path_ + ": GGUF key " + key + " entry '" + entry + "' is not key:integer");
        }
        out.emplace_back(entry.substr(0, colon), value);
    }
    return out;
}

} // namespace vwedjat
