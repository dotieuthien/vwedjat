#include "core/model_loader.hpp"

#include "core/gguf_loader.hpp"
#include "core/safetensors_loader.hpp"

#include <ggml-alloc.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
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

ModelLoader::~ModelLoader() {
    if (ctx_) ggml_free(ctx_); // still ours when load() was not called or threw
}

//
// hparams
//

namespace {

template <typename T>
T need(const std::optional<T> & value, const char * key) {
    if (!value) {
        throw std::runtime_error(std::string("missing hparam: ") + (key ? key : "(not in this format)"));
    }
    return *value;
}

} // namespace

std::string ModelLoader::get_str(Key key) const {
    const char * k = name_of(key);
    return need(k ? find_str(k) : std::nullopt, k);
}

uint32_t ModelLoader::get_u32(Key key) const {
    const char * k = name_of(key);
    return need(k ? find_u32(k) : std::nullopt, k);
}

float ModelLoader::get_f32(Key key) const {
    const char * k = name_of(key);
    return need(k ? find_f32(k) : std::nullopt, k);
}

bool ModelLoader::get_bool(Key key) const {
    const char * k = name_of(key);
    return need(k ? find_bool(k) : std::nullopt, k);
}

std::vector<std::string> ModelLoader::get_str_array(Key key) const {
    const char * k = name_of(key);
    return need(k ? find_str_array(k) : std::nullopt, k);
}

std::vector<int64_t> ModelLoader::get_int_array(Key key) const {
    const char * k = name_of(key);
    return need(k ? find_int_array(k) : std::nullopt, k);
}

std::vector<std::pair<std::string, int64_t>> ModelLoader::get_str_int_map(Key key) const {
    const char * k = name_of(key);
    return need(k ? find_str_int_map(k) : std::nullopt, k);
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

//
// weights
//

namespace {

std::string shape_str(const std::vector<int64_t> & shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        s += (i ? ", " : "") + (shape[i] < 0 ? std::string("*") : std::to_string(shape[i]));
    }
    return s + "]";
}

// Dimensions of size 1 do not change the bytes, so they are left out of the
// comparison: {1024, 1}, {1, 1024} and {1024} are the same tensor.
std::vector<int64_t> squeezed(const std::vector<int64_t> & shape) {
    std::vector<int64_t> out;
    for (int64_t d : shape) {
        if (d != 1) out.push_back(d);
    }
    return out;
}

// The declared shape with each -1 taken from the file, or empty when they differ.
std::vector<int64_t> match_shape(const std::vector<int64_t> & want, const std::vector<int64_t> & have) {
    const auto w = squeezed(want), h = squeezed(have);
    if (w.size() != h.size()) return {};
    std::vector<int64_t> out = want;
    size_t k = 0; // position in w / h
    for (int64_t & d : out) {
        if (d == 1) continue;
        if (w[k] >= 0 && w[k] != h[k]) return {};
        d = h[k++];
    }
    return out;
}

} // namespace

Weights::~Weights() {
    if (buffer_) ggml_backend_buffer_free(buffer_);
    if (ctx_)    ggml_free(ctx_);
}

size_t Weights::bytes() const {
    return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0;
}

void ModelLoader::rename(Format format, const std::vector<NameRule> & rules) {
    if (ctx_ || loaded_) {
        throw std::logic_error("ModelLoader: rename() after tensors were declared");
    }
    if (format != this->format()) return;
    for (const NameRule & r : rules) rules_.emplace_back(r.pattern, r.replacement);
}

namespace {

// tensors the model computes (computed()), besides one descriptor per file tensor; a
// model may derive one from each of many file tensors (e.g. a bias adjusted at load)
constexpr size_t kMaxComputed = 512;

} // namespace

void ModelLoader::prepare() {
    if (ctx_ || loaded_) return;
    const auto & all = tensors();
    std::vector<std::pair<std::regex, std::string>> rules;
    for (const auto & [pattern, replacement] : rules_) rules.emplace_back(std::regex(pattern), replacement);
    names_.resize(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
        std::string name = all[i].name;
        for (const auto & [re, replacement] : rules) name = std::regex_replace(name, re, replacement);
        if (!index_.emplace(name, i).second) {
            throw std::runtime_error(path() + ": tensors '" + all[index_.at(name)].name + "' and '" + all[i].name +
                                     "' are both renamed to '" + name + "'");
        }
        names_[i] = std::move(name);
    }
    used_.assign(all.size(), false);
    // room for one descriptor per tensor; the data lives in the backend buffer
    const ggml_init_params params = {
        /*mem_size   =*/ ggml_tensor_overhead() * (all.size() + kMaxComputed + 1),
        /*mem_buffer =*/ nullptr,
        /*no_alloc   =*/ true,
    };
    ctx_ = ggml_init(params);
    if (!ctx_) {
        throw std::runtime_error("ModelLoader: cannot create a ggml context");
    }
}

std::string ModelLoader::where(const std::string & name) const {
    const auto it = index_.find(name);
    const std::string & original = it == index_.end() ? name : tensors()[it->second].name;
    return path() + ": tensor '" + name + "'" + (original == name ? "" : " ('" + original + "' in the file)");
}

ggml_tensor * ModelLoader::new_tensor(const std::string & name, ggml_type type, const std::vector<int64_t> & shape) {
    int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    std::copy(shape.begin(), shape.end(), ne);
    ggml_tensor * t = ggml_new_tensor(ctx_, type, GGML_MAX_DIMS, ne);
    ggml_set_name(t, name.c_str());
    return t;
}

const TensorInfo & ModelLoader::check(const std::string & name, const std::vector<int64_t> & shape) {
    if (loaded_) {
        throw std::logic_error("ModelLoader: " + name + " declared after load()");
    }
    const size_t       idx  = index_.at(name);
    const TensorInfo & info = tensors()[idx];
    if (used_[idx]) {
        throw std::logic_error("ModelLoader: " + where(name) + " declared twice");
    }
    if (info.type == GGML_TYPE_COUNT) {
        throw std::runtime_error(where(name) + " has type " + info.dtype + ", which ggml cannot load");
    }
    if (shape.empty() || shape.size() > GGML_MAX_DIMS) {
        throw std::logic_error("ModelLoader: " + where(name) + " declared with " +
                               std::to_string(shape.size()) + " dimensions");
    }
    const std::vector<int64_t> resolved = match_shape(shape, info.shape);
    if (resolved.empty()) {
        throw std::runtime_error(where(name) + ": expected shape " + shape_str(shape) + ", file has " +
                                 shape_str(info.shape));
    }
    int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    std::copy(resolved.begin(), resolved.end(), ne);
    if (ne[0] % ggml_blck_size(info.type) != 0) {
        throw std::runtime_error(where(name) + ": row of " + std::to_string(ne[0]) + " values is not a whole number of " +
                                 info.dtype + " blocks");
    }
    const size_t expected = ggml_row_size(info.type, ne[0]) * size_t(ne[1] * ne[2] * ne[3]);
    if (info.size != expected) {
        throw std::runtime_error(where(name) + ": holds " + std::to_string(info.size) + " bytes, a " + info.dtype + " " +
                                 shape_str(info.shape) + " tensor needs " + std::to_string(expected));
    }
    used_[idx] = true;
    return info;
}

ggml_tensor * ModelLoader::require(const std::string & name, const std::vector<int64_t> & shape) {
    prepare();
    if (!index_.count(name)) {
        throw std::runtime_error(path() + ": missing tensor '" + name + "'");
    }
    const TensorInfo & info = check(name, shape);
    ggml_tensor * t = new_tensor(name, info.type, match_shape(shape, info.shape));
    declared_.push_back({t, index_.at(name), 0});
    return t;
}

ggml_tensor * ModelLoader::require_stacked(const std::string & name, const std::vector<Part> & parts) {
    prepare();
    if (parts.empty()) throw std::logic_error("ModelLoader: '" + name + "' stacked from no tensor");
    std::vector<int64_t>  shape;
    ggml_type             type = GGML_TYPE_COUNT;
    std::vector<Declared> stacked;
    size_t                bytes = 0;
    for (const Part & part : parts) {
        if (!index_.count(part.name)) {
            throw std::runtime_error(path() + ": missing tensor '" + part.name + "'");
        }
        const TensorInfo &         info     = check(part.name, part.shape);
        const std::vector<int64_t> resolved = match_shape(part.shape, info.shape);
        if (shape.empty()) {
            shape = resolved;
            type  = info.type;
        } else if (info.type != type || resolved.size() != shape.size() ||
                   !std::equal(resolved.begin(), resolved.end() - 1, shape.begin())) {
            throw std::runtime_error(where(part.name) + ": " + info.dtype + " " + shape_str(resolved) + " cannot be stacked on " +
                                     ggml_type_name(type) + " " + shape_str(shape) + " ('" + parts[0].name + "')");
        } else {
            shape.back() += resolved.back();
        }
        stacked.push_back({nullptr, index_.at(part.name), bytes});
        bytes += info.size;
    }
    ggml_tensor * t = new_tensor(name, type, shape);
    for (Declared & d : stacked) {
        d.tensor = t;
        declared_.push_back(d);
    }
    return t;
}

ggml_tensor * ModelLoader::computed(const std::string & name, const std::vector<int64_t> & shape, std::vector<float> data) {
    prepare();
    if (loaded_) throw std::logic_error("ModelLoader: " + name + " declared after load()");
    if (shape.empty() || shape.size() > GGML_MAX_DIMS) {
        throw std::logic_error("ModelLoader: computed tensor '" + name + "' with " + std::to_string(shape.size()) +
                               " dimensions");
    }
    if (computed_.size() == kMaxComputed) {
        throw std::logic_error("ModelLoader: more than " + std::to_string(kMaxComputed) + " computed tensors");
    }
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    if (n != int64_t(data.size())) {
        throw std::logic_error("ModelLoader: computed tensor '" + name + "' " + shape_str(shape) + " needs " +
                               std::to_string(n) + " values, got " + std::to_string(data.size()));
    }
    computed_.emplace_back(new_tensor(name, GGML_TYPE_F32, shape), std::move(data));
    return computed_.back().first;
}

ggml_tensor * ModelLoader::optional(const std::string & name, const std::vector<int64_t> & shape) {
    prepare();
    return index_.count(name) ? require(name, shape) : nullptr;
}

std::vector<float> ModelLoader::read_host(const std::string & name, const std::vector<int64_t> & shape) {
    prepare();
    if (!index_.count(name)) {
        throw std::runtime_error(path() + ": missing tensor '" + name + "'");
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

void ModelLoader::ignore_prefix(const std::string & prefix) {
    ignored_.push_back(prefix);
}

void ModelLoader::ignore_file(const std::string & name) {
    ignored_files_.push_back(name);
}

ggml_tensor * ModelLoader::require_f32(const std::string & name, const std::vector<int64_t> & shape) {
    prepare();
    if (!index_.count(name)) {
        throw std::runtime_error(path() + ": missing tensor '" + name + "'");
    }
    const TensorInfo & info = check(name, shape);
    if (info.type != GGML_TYPE_F32 && !ggml_get_type_traits(info.type)->to_float) {
        throw std::runtime_error(where(name) + ": cannot convert " + info.dtype + " to float");
    }
    ggml_tensor * t = new_tensor(name, GGML_TYPE_F32, match_shape(shape, info.shape));
    declared_.push_back({t, index_.at(name), 0});
    return t;
}

std::unique_ptr<Weights> ModelLoader::load(ggml_backend_dev_t device) {
    if (!device) {
        throw std::invalid_argument("ModelLoader::load: no device");
    }
    if (loaded_) {
        throw std::logic_error("ModelLoader: load() called twice");
    }
    prepare();
    loaded_ = true;

    // 1. every file tensor is accounted for
    std::vector<std::string> unused;
    const auto & all = tensors();
    for (size_t i = 0; i < all.size(); ++i) {
        const std::string & name = names_[i];
        const std::string file = fs::path(all[i].file).filename().string();
        const bool ignored = std::any_of(ignored_.begin(), ignored_.end(),
                                         [&](const std::string & p) { return name.compare(0, p.size(), p) == 0; }) ||
                             std::find(ignored_files_.begin(), ignored_files_.end(), file) != ignored_files_.end();
        if (!used_[i] && !ignored) unused.push_back(name);
    }
    if (!unused.empty()) {
        std::string list;
        for (size_t i = 0; i < unused.size() && i < 5; ++i) list += (i ? ", " : "") + unused[i];
        if (unused.size() > 5) list += ", ...";
        throw std::runtime_error(path() + ": " + std::to_string(unused.size()) +
                                 " tensor(s) not used by the model: " + list);
    }

    // 2. the data fits in its file
    std::map<std::string, uint64_t> file_sizes;
    for (const Declared & d : declared_) {
        const size_t       i    = d.index;
        const TensorInfo & info = all[i];
        if (!file_sizes.count(info.file)) file_sizes[info.file] = fs::file_size(info.file);
        if (info.offset + info.size > file_sizes[info.file]) {
            throw std::runtime_error(where(names_[i]) + ": file is truncated");
        }
    }

    auto weights = std::unique_ptr<Weights>(new Weights());
    weights->device_ = device;
    if (declared_.empty() && computed_.empty()) {
        return weights;
    }

    // 3. one buffer for every tensor
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, buft);
    if (!buffer) {
        const size_t needed = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx_, buft);
        throw std::runtime_error("cannot allocate " + std::to_string(needed >> 20) + " MiB of weights on " +
                                 ggml_backend_dev_name(device));
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    weights->ctx_    = ctx_;
    weights->buffer_ = buffer;
    weights->count_  = computed_.size();
    for (const Declared & d : declared_) weights->count_ += d.offset == 0; // a stacked tensor once
    ctx_ = nullptr; // owned by `weights` from here, also if reading throws

    // 4. read, one file at a time in offset order
    auto order = declared_;
    std::sort(order.begin(), order.end(), [&](const auto & a, const auto & b) {
        const TensorInfo & x = all[a.index], & y = all[b.index];
        return x.file != y.file ? x.file < y.file : x.offset < y.offset;
    });
    const bool host = ggml_backend_buffer_is_host(buffer);
    std::vector<char>  staging;
    std::vector<float> floats; // a tensor declared with require_f32(), converted
    std::ifstream in;
    std::string open_file;
    for (const Declared & d : order) {
        ggml_tensor * const t    = d.tensor;
        const size_t        i    = d.index;
        const TensorInfo &  info = all[i];
        if (info.file != open_file) {
            in = std::ifstream(info.file, std::ios::binary);
            if (!in) throw std::runtime_error("cannot open " + info.file);
            open_file = info.file;
        }
        const bool convert = t->type != info.type;
        char * dst = static_cast<char *>(t->data) + d.offset;
        if (!host || convert) {
            staging.resize(info.size);
            dst = staging.data();
        }
        in.seekg(std::streamoff(info.offset));
        if (!in.read(dst, std::streamsize(info.size))) {
            throw std::runtime_error(where(names_[i]) + ": read failed");
        }
        if (convert) {
            floats.resize(size_t(ggml_nelements(t)));
            ggml_get_type_traits(info.type)->to_float(dst, floats.data(), int64_t(floats.size()));
            ggml_backend_tensor_set(t, floats.data(), 0, floats.size() * sizeof(float));
        } else if (!host) {
            ggml_backend_tensor_set(t, dst, d.offset, info.size);
        }
    }
    for (const auto & [t, data] : computed_) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
    }
    computed_.clear();
    return weights;
}

} // namespace vwedjat
