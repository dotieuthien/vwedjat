#pragma once

// Reads a checkpoint, whatever the format:
//   - model.gguf                       metadata + tensors in one file
//   - model_dir/ with config.json      hparams in config.json, tensors in *.safetensors
//   - model.safetensors                config.json is read from the same folder
//
// Models read hparams through Key, which names the same value in both formats,
// so each model has one loading path.
//
// Weights: the model declares every tensor it uses, with the shape its hparams imply,
// then loads them all onto one device:
//
//     auto ml = ModelLoader::open(path);
//     w.q    = ml->require ("encoder.layers.0.self_attn.linear_q.weight", {d, d});
//     w.bias = ml->optional("some.bias", {d});              // nullptr when absent
//     fb     = ml->read_host("preprocessor.fb", {257, 128}); // floats on the CPU
//     weights_ = ml->load(device);
//
// Shapes are in ggml order (innermost first, see TensorInfo). -1 accepts any size,
// for a dimension no hparam gives. The tensor's type is the file's: nothing is
// converted. Everything is checked before any data is read: each required tensor
// exists, its shape and byte size match, and every tensor of the file is used,
// read_host'ed or under an ignore_prefix. A tensor left over means the converter and
// the model disagree, so it is an error.

#include <ggml-backend.h>
#include <ggml.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vwedjat {

enum class Format { GGUF, Safetensors };

const char * to_string(Format format);

// The same hparam as named in each format; nullptr = not available in that format.
// Safetensors keys are dotted paths into config.json ("encoder.n_layers", "dims.0").
struct Key {
    const char * gguf;
    const char * hf;
};

// One tensor of the checkpoint, described the same way for both formats.
struct TensorInfo {
    std::string          name;
    ggml_type            type;   // GGML_TYPE_COUNT when ggml has no such type (safetensors I64, F64, ...)
    std::string          dtype;  // the type as the file spells it ("q8_0", "BF16", "I64"), for messages
    std::vector<int64_t> shape;  // ggml order: shape[0] is the innermost (contiguous) dimension.
                                 // A PyTorch [out, in] weight is {in, out}.
    std::string          file;   // file holding the data
    uint64_t             offset; // byte offset of the data in `file`
    uint64_t             size;   // bytes
};

// The loaded weights of a model: one ggml context and one backend buffer on one device.
// The model keeps it and holds pointers to its tensors. Read-only after load, so the
// stage threads share it without locks.
class Weights {
public:
    ~Weights();
    Weights(const Weights &) = delete;
    Weights & operator=(const Weights &) = delete;

    ggml_backend_dev_t device() const { return device_; }
    size_t             bytes()  const;                    // device memory
    size_t             count()  const { return count_; }  // tensors

private:
    friend class ModelLoader;
    Weights() = default;

    ggml_context *        ctx_    = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_backend_dev_t    device_ = nullptr;
    size_t                count_  = 0;
};

class ModelLoader {
public:
    // GgufLoader or SafetensorsLoader, picked from the path; throws std::runtime_error
    static std::unique_ptr<ModelLoader> open(const std::string & path);

    ModelLoader() = default;
    virtual ~ModelLoader();
    ModelLoader(const ModelLoader &) = delete;
    ModelLoader & operator=(const ModelLoader &) = delete;

    virtual Format                          format()  const = 0;
    virtual const std::string &             path()    const = 0;
    virtual const std::vector<TensorInfo> & tensors() const = 0;

    // throw std::runtime_error when missing or of the wrong type
    std::string get_str (Key key) const;
    uint32_t    get_u32 (Key key) const;
    float       get_f32 (Key key) const;
    bool        get_bool(Key key) const;
    std::vector<std::string> get_str_array(Key key) const;

    // fallback when missing; still throw on the wrong type
    std::string get_str (Key key, const std::string & fallback) const;
    uint32_t    get_u32 (Key key, uint32_t fallback) const;
    float       get_f32 (Key key, float fallback) const;
    bool        get_bool(Key key, bool fallback) const;

    // nullptr when the checkpoint has no tensor of that name
    const TensorInfo * find_tensor(const std::string & name) const;

    // Declare a tensor; no data is read yet. The pointer stays valid in the Weights
    // that load() returns. Throws std::runtime_error when missing or mismatched.
    ggml_tensor * require (const std::string & name, const std::vector<int64_t> & shape);
    ggml_tensor * optional(const std::string & name, const std::vector<int64_t> & shape);

    // A small tensor needed on the CPU (e.g. a mel filterbank), read now and
    // converted to float. Counts as used.
    std::vector<float> read_host(const std::string & name, const std::vector<int64_t> & shape);

    // File tensors starting with `prefix` are not needed by the model.
    void ignore_prefix(const std::string & prefix);

    // Check that every file tensor is accounted for, allocate one buffer on `device`,
    // read the declared tensors into it. Call once.
    std::unique_ptr<Weights> load(ggml_backend_dev_t device);

protected:
    // std::nullopt when the key is missing
    virtual std::optional<std::string> find_str (const std::string & key) const = 0;
    virtual std::optional<uint32_t>    find_u32 (const std::string & key) const = 0;
    virtual std::optional<float>       find_f32 (const std::string & key) const = 0;
    virtual std::optional<bool>        find_bool(const std::string & key) const = 0;
    virtual std::optional<std::vector<std::string>> find_str_array(const std::string & key) const = 0;

private:
    const char * name_of(Key key) const { return format() == Format::GGUF ? key.gguf : key.hf; }

    // weight declaration; set up on the first declare, once the subclass has read the header
    void               prepare();
    const TensorInfo & check(const std::string & name, const std::vector<int64_t> & shape);
    std::string        where(const std::string & name) const; // "<file>: tensor '<name>'"

    ggml_context *                                 ctx_ = nullptr; // tensor descriptors, until load()
    std::unordered_map<std::string, size_t>        index_;         // name -> tensors() index
    std::vector<bool>                              used_;
    std::vector<std::string>                       ignored_;
    std::vector<std::pair<ggml_tensor *, size_t>>  declared_;      // tensor, tensors() index
    bool                                           loaded_ = false;
};

} // namespace vwedjat
