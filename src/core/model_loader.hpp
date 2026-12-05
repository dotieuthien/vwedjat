#pragma once

// Reads a checkpoint, whatever the format:
//   - model.gguf                       metadata + tensors in one file
//   - model_dir/ with config.json      hparams in config.json, tensors in *.safetensors
//   - model.safetensors                config.json is read from the same folder
//
// Models read hparams through Key, which names the same value in both formats,
// so each model has one loading path.

#include <ggml.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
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

class ModelLoader {
public:
    // GgufLoader or SafetensorsLoader, picked from the path; throws std::runtime_error
    static std::unique_ptr<ModelLoader> open(const std::string & path);

    virtual ~ModelLoader() = default;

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

    // Tensor data is read by WeightLoader (core/weights.hpp).

protected:
    // std::nullopt when the key is missing
    virtual std::optional<std::string> find_str (const std::string & key) const = 0;
    virtual std::optional<uint32_t>    find_u32 (const std::string & key) const = 0;
    virtual std::optional<float>       find_f32 (const std::string & key) const = 0;
    virtual std::optional<bool>        find_bool(const std::string & key) const = 0;
    virtual std::optional<std::vector<std::string>> find_str_array(const std::string & key) const = 0;

private:
    const char * name_of(Key key) const { return format() == Format::GGUF ? key.gguf : key.hf; }
};

} // namespace vwedjat
