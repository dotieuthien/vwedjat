#pragma once

#include "core/model_loader.hpp"

struct gguf_context;
struct ggml_context;

namespace vwedjat {

// Reads the GGUF header (metadata + tensor descriptors), no weights.
class GgufLoader : public ModelLoader {
public:
    explicit GgufLoader(const std::string & path);
    ~GgufLoader() override;

    GgufLoader(const GgufLoader &) = delete; // owns gguf_ / meta_
    GgufLoader & operator=(const GgufLoader &) = delete;

    Format                          format()  const override { return Format::GGUF; }
    const std::string &             path()    const override { return path_; }
    const std::vector<TensorInfo> & tensors() const override { return tensors_; }

protected:
    std::optional<std::string> find_str (const std::string & key) const override;
    std::optional<uint32_t>    find_u32 (const std::string & key) const override;
    std::optional<float>       find_f32 (const std::string & key) const override;
    std::optional<bool>        find_bool(const std::string & key) const override;
    std::optional<std::vector<std::string>> find_str_array(const std::string & key) const override;
    std::optional<std::vector<int64_t>>     find_int_array(const std::string & key) const override;
    std::optional<std::vector<std::pair<std::string, int64_t>>> find_str_int_map(const std::string & key) const override;

private:
    std::string             path_;
    gguf_context *          gguf_ = nullptr;
    ggml_context *          meta_ = nullptr; // tensor shapes
    std::vector<TensorInfo> tensors_;
};

} // namespace vwedjat
