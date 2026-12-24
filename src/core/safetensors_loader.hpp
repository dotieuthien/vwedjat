#pragma once

#include "core/model_loader.hpp"

#include <nlohmann/json.hpp>

#include <map>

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
    std::optional<std::vector<int64_t>>     find_int_array(const std::string & key) const override;
    std::optional<std::vector<std::pair<std::string, int64_t>>> find_str_int_map(const std::string & key) const override;

private:
    void read_header(const std::string & file);

    // value at "[file.json:]dotted.path" (config.json when no file), nullptr when missing
    const nlohmann::json * lookup(const std::string & key) const;

    std::string             path_;
    std::string             dir_;
    nlohmann::json          config_;
    mutable std::map<std::string, nlohmann::json> other_; // other JSON files, read on first use
    std::vector<TensorInfo> tensors_;
};

} // namespace vwedjat
