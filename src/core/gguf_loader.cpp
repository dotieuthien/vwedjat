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

} // namespace vwedjat
