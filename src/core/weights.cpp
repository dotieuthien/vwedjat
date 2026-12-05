#include "core/weights.hpp"

#include <ggml-alloc.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>

namespace vwedjat {

namespace fs = std::filesystem;

namespace {

std::string shape_str(const std::vector<int64_t> & shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        s += (i ? ", " : "") + (shape[i] < 0 ? std::string("*") : std::to_string(shape[i]));
    }
    return s + "]";
}

// ggml_n_dims drops trailing 1s, so {1024, 1} and {1024} are the same shape
std::vector<int64_t> trimmed(std::vector<int64_t> shape) {
    while (shape.size() > 1 && shape.back() == 1) shape.pop_back();
    return shape;
}

bool shape_matches(const std::vector<int64_t> & want, const std::vector<int64_t> & have) {
    const auto w = trimmed(want), h = trimmed(have);
    if (w.size() != h.size()) return false;
    for (size_t i = 0; i < w.size(); ++i) {
        if (w[i] >= 0 && w[i] != h[i]) return false;
    }
    return true;
}

} // namespace

//
// Weights
//

Weights::~Weights() {
    if (buffer_) ggml_backend_buffer_free(buffer_);
    if (ctx_)    ggml_free(ctx_);
}

ggml_tensor * Weights::get(const std::string & name) const {
    const auto it = by_name_.find(name);
    if (it == by_name_.end()) {
        throw std::out_of_range("no loaded weight named " + name);
    }
    return it->second;
}

size_t Weights::bytes() const {
    return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0;
}

//
// WeightLoader
//

WeightLoader::WeightLoader(const ModelLoader & file, ggml_backend_dev_t device)
    : file_(file), device_(device), used_(file.tensors().size(), false) {
    if (!device_) {
        throw std::invalid_argument("WeightLoader: no device");
    }
    const auto & tensors = file_.tensors();
    for (size_t i = 0; i < tensors.size(); ++i) {
        index_.emplace(tensors[i].name, i);
    }
    // room for one descriptor per file tensor; the data lives in the backend buffer
    const ggml_init_params params = {
        /*mem_size   =*/ ggml_tensor_overhead() * (tensors.size() + 1),
        /*mem_buffer =*/ nullptr,
        /*no_alloc   =*/ true,
    };
    ctx_ = ggml_init(params);
    if (!ctx_) {
        throw std::runtime_error("WeightLoader: cannot create a ggml context");
    }
}

WeightLoader::~WeightLoader() {
    if (ctx_) ggml_free(ctx_); // still ours when load() was not called or threw
}

std::string WeightLoader::where(const std::string & name) const {
    return file_.path() + ": tensor '" + name + "'";
}

const TensorInfo & WeightLoader::check(const std::string & name, const std::vector<int64_t> & shape) {
    if (loaded_) {
        throw std::logic_error("WeightLoader: " + name + " declared after load()");
    }
    const TensorInfo & info = file_.tensors()[index_.at(name)];
    if (used_[index_.at(name)]) {
        throw std::logic_error("WeightLoader: " + where(name) + " declared twice");
    }
    if (info.type == GGML_TYPE_COUNT) {
        throw std::runtime_error(where(name) + " has type " + info.dtype + ", which ggml cannot load");
    }
    if (shape.empty() || shape.size() > GGML_MAX_DIMS) {
        throw std::logic_error("WeightLoader: " + where(name) + " declared with " +
                               std::to_string(shape.size()) + " dimensions");
    }
    if (!shape_matches(shape, info.shape)) {
        throw std::runtime_error(where(name) + ": expected shape " + shape_str(shape) + ", file has " +
                                 shape_str(info.shape));
    }
    if (info.shape.size() > GGML_MAX_DIMS) {
        throw std::runtime_error(where(name) + " has " + std::to_string(info.shape.size()) + " dimensions");
    }
    int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    std::copy(info.shape.begin(), info.shape.end(), ne);
    if (ne[0] % ggml_blck_size(info.type) != 0) {
        throw std::runtime_error(where(name) + ": row of " + std::to_string(ne[0]) + " values is not a whole number of " +
                                 info.dtype + " blocks");
    }
    const size_t expected = ggml_row_size(info.type, ne[0]) * size_t(ne[1] * ne[2] * ne[3]);
    if (info.size != expected) {
        throw std::runtime_error(where(name) + ": holds " + std::to_string(info.size) + " bytes, a " + info.dtype + " " +
                                 shape_str(info.shape) + " tensor needs " + std::to_string(expected));
    }
    used_[index_.at(name)] = true;
    return info;
}

ggml_tensor * WeightLoader::require(const std::string & name, const std::vector<int64_t> & shape) {
    if (!index_.count(name)) {
        throw std::runtime_error(file_.path() + ": missing tensor '" + name + "'");
    }
    const TensorInfo & info = check(name, shape);
    int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    std::copy(info.shape.begin(), info.shape.end(), ne);
    ggml_tensor * t = ggml_new_tensor(ctx_, info.type, GGML_MAX_DIMS, ne);
    ggml_set_name(t, name.c_str());
    declared_.emplace_back(t, index_.at(name));
    return t;
}

ggml_tensor * WeightLoader::optional(const std::string & name, const std::vector<int64_t> & shape) {
    return index_.count(name) ? require(name, shape) : nullptr;
}

std::vector<float> WeightLoader::read_host(const std::string & name, const std::vector<int64_t> & shape) {
    if (!index_.count(name)) {
        throw std::runtime_error(file_.path() + ": missing tensor '" + name + "'");
    }
    const TensorInfo & info = check(name, shape);
    const auto * traits = ggml_get_type_traits(info.type);
    if (info.type != GGML_TYPE_F32 && !traits->to_float) {
        throw std::runtime_error(where(name) + ": cannot convert " + info.dtype + " to float");
    }

    std::vector<char> raw(info.size);
    std::ifstream in(info.file, std::ios::binary);
    in.seekg(std::streamoff(info.offset));
    if (!in.read(raw.data(), std::streamsize(raw.size()))) {
        throw std::runtime_error(where(name) + ": file is truncated");
    }
    int64_t n = 1;
    for (int64_t d : info.shape) n *= d;
    std::vector<float> out(static_cast<size_t>(n));
    if (info.type == GGML_TYPE_F32) {
        std::copy_n(reinterpret_cast<const float *>(raw.data()), n, out.data());
    } else {
        traits->to_float(raw.data(), out.data(), n);
    }
    return out;
}

void WeightLoader::ignore_prefix(const std::string & prefix) {
    ignored_.push_back(prefix);
}

std::unique_ptr<Weights> WeightLoader::load() {
    if (loaded_) {
        throw std::logic_error("WeightLoader: load() called twice");
    }
    loaded_ = true;

    // 1. every file tensor is accounted for
    std::vector<std::string> unused;
    const auto & tensors = file_.tensors();
    for (size_t i = 0; i < tensors.size(); ++i) {
        const std::string & name = tensors[i].name;
        const bool ignored = std::any_of(ignored_.begin(), ignored_.end(),
                                         [&](const std::string & p) { return name.compare(0, p.size(), p) == 0; });
        if (!used_[i] && !ignored) unused.push_back(name);
    }
    if (!unused.empty()) {
        std::string list;
        for (size_t i = 0; i < unused.size() && i < 5; ++i) list += (i ? ", " : "") + unused[i];
        if (unused.size() > 5) list += ", ...";
        throw std::runtime_error(file_.path() + ": " + std::to_string(unused.size()) +
                                 " tensor(s) not used by the model: " + list);
    }

    // 2. the data fits in its file
    std::map<std::string, uint64_t> file_sizes;
    for (const auto & [t, i] : declared_) {
        const TensorInfo & info = tensors[i];
        if (!file_sizes.count(info.file)) file_sizes[info.file] = fs::file_size(info.file);
        if (info.offset + info.size > file_sizes[info.file]) {
            throw std::runtime_error(where(info.name) + ": file is truncated");
        }
    }

    auto weights = std::unique_ptr<Weights>(new Weights());
    weights->device_ = device_;
    if (declared_.empty()) {
        return weights;
    }

    // 3. one buffer for every tensor
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device_);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, buft);
    if (!buffer) {
        const size_t need = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx_, buft);
        throw std::runtime_error("cannot allocate " + std::to_string(need >> 20) + " MiB of weights on " +
                                 ggml_backend_dev_name(device_));
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    weights->ctx_    = ctx_;
    weights->buffer_ = buffer;
    ctx_ = nullptr; // owned by `weights` from here, also if reading throws

    // 4. read, one file at a time in offset order
    auto order = declared_;
    std::sort(order.begin(), order.end(), [&](const auto & a, const auto & b) {
        const TensorInfo & x = tensors[a.second], & y = tensors[b.second];
        return x.file != y.file ? x.file < y.file : x.offset < y.offset;
    });
    const bool host = ggml_backend_buffer_is_host(buffer);
    std::vector<char> staging;
    std::ifstream in;
    std::string open_file;
    for (const auto & [t, i] : order) {
        const TensorInfo & info = tensors[i];
        if (info.file != open_file) {
            in = std::ifstream(info.file, std::ios::binary);
            if (!in) throw std::runtime_error("cannot open " + info.file);
            open_file = info.file;
        }
        char * dst = static_cast<char *>(t->data);
        if (!host) {
            staging.resize(info.size);
            dst = staging.data();
        }
        in.seekg(std::streamoff(info.offset));
        if (!in.read(dst, std::streamsize(info.size))) {
            throw std::runtime_error(where(info.name) + ": read failed");
        }
        if (!host) {
            ggml_backend_tensor_set(t, dst, 0, info.size);
        }
        weights->by_name_.emplace(info.name, t);
    }
    return weights;
}

} // namespace vwedjat
