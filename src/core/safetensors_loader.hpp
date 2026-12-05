#pragma once

#include "core/model_loader.hpp"

#include <nlohmann/json.hpp>

namespace vwedjat {

// HF-style checkpoint: config.json for hparams, one or more *.safetensors for tensors.
// Reads headers only, no weights.
class SafetensorsLoader : public ModelLoader {
public:
    // `path` is the model folder or one .safetensors file inside it
    explicit SafetensorsLoader(const std::string & path);

    Format                          format()  const override { return Format::Safetensors; }
    const std::string &             path()    const override { return path_; }
    const std::vector<TensorInfo> & tensors() const override { return tensors_; }

protected:
    std::optional<std::string> find_str (const std::string & key) const override;
    std::optional<uint32_t>    find_u32 (const std::string & key) const override;
    std::optional<float>       find_f32 (const std::string & key) const override;
    std::optional<bool>        find_bool(const std::string & key) const override;
    std::optional<std::vector<std::string>> find_str_array(const std::string & key) const override;

private:
    void read_header(const std::string & file);

    // config.json value at a dotted path, nullptr when missing
    const nlohmann::json * lookup(const std::string & key) const;

    std::string             path_;
    nlohmann::json          config_;
    std::vector<TensorInfo> tensors_;
};

} // namespace vwedjat
