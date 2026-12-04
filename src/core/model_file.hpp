#pragma once

// One model on disk, whatever the format:
//   - model.gguf                       metadata + tensors in one file
//   - model_dir/ with config.json      hparams in config.json, tensors in *.safetensors
//   - model.safetensors                config.json is read from the same folder
//
// Models read hparams through Key, which names the same value in both formats,
// so each model has one loading path.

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

struct TensorInfo {
    std::string          name;
    std::string          dtype;  // "F32", "BF16", "Q8_0", ...
    std::vector<int64_t> shape;
    std::string          file;   // file holding the data
    uint64_t             offset; // byte offset of the data in `file`
    uint64_t             size;   // bytes
};

class ModelFile {
public:
    virtual ~ModelFile() = default;

    virtual Format                          format()  const = 0;
    virtual const std::string &             path()    const = 0;
    virtual const std::vector<TensorInfo> & tensors() const = 0;

    // throw std::runtime_error when missing or of the wrong type
    std::string get_str (Key key) const;
    uint32_t    get_u32 (Key key) const;
    float       get_f32 (Key key) const;
    bool        get_bool(Key key) const;

    // fallback when missing; still throw on the wrong type
    std::string get_str (Key key, const std::string & fallback) const;
    uint32_t    get_u32 (Key key, uint32_t fallback) const;
    bool        get_bool(Key key, bool fallback) const;

    // TODO: load tensor data onto a ggml backend buffer

protected:
    // std::nullopt when the key is missing
    virtual std::optional<std::string> find_str (const std::string & key) const = 0;
    virtual std::optional<uint32_t>    find_u32 (const std::string & key) const = 0;
    virtual std::optional<float>       find_f32 (const std::string & key) const = 0;
    virtual std::optional<bool>        find_bool(const std::string & key) const = 0;

private:
    const char * name_of(Key key) const { return format() == Format::GGUF ? key.gguf : key.hf; }
};

// picks the format from the path; throws std::runtime_error
std::unique_ptr<ModelFile> open_model_file(const std::string & path);

} // namespace vwedjat
