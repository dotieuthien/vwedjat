#pragma once

// Weight loading: checkpoint tensors -> ggml tensors on one device.
//
// A model declares every tensor it uses, with the shape its hparams imply:
//
//     WeightLoader ld(file, device);
//     w.q    = ld.require ("encoder.layers.0.self_attn.linear_q.weight", {d, d});
//     w.bias = ld.optional("some.bias", {d});              // nullptr when absent
//     fb     = ld.read_host("preprocessor.fb", {257, 128}); // floats on the CPU
//     weights_ = ld.load();
//
// Shapes are in ggml order (innermost first, see TensorInfo). -1 accepts any size,
// for a dimension no hparam gives. The tensor's type is the file's: nothing is
// converted. Everything is checked before any data is read: each required tensor
// exists, its shape and byte size match, and every tensor of the file is used,
// read_host'ed or under an ignore_prefix. A tensor left over means the converter and
// the model disagree, so it is an error.

#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vwedjat {

// The loaded weights of a model: one ggml context and one backend buffer.
// Read-only after load, so the stage threads share them without locks.
class Weights {
public:
    ~Weights();
    Weights(const Weights &) = delete;
    Weights & operator=(const Weights &) = delete;

    ggml_tensor *      get(const std::string & name) const; // throws std::out_of_range when unknown
    ggml_backend_dev_t device() const { return device_; }
    size_t             bytes()  const;                      // device memory
    size_t             count()  const { return by_name_.size(); }

private:
    friend class WeightLoader;
    Weights() = default;

    ggml_context *                                  ctx_    = nullptr;
    ggml_backend_buffer_t                           buffer_ = nullptr;
    ggml_backend_dev_t                              device_ = nullptr;
    std::unordered_map<std::string, ggml_tensor *> by_name_;
};

class WeightLoader {
public:
    WeightLoader(const ModelLoader & file, ggml_backend_dev_t device);
    ~WeightLoader();
    WeightLoader(const WeightLoader &) = delete;
    WeightLoader & operator=(const WeightLoader &) = delete;

    // Declare a tensor; no data is read yet. The pointer stays valid in the Weights
    // that load() returns. Throws std::runtime_error when missing or mismatched.
    ggml_tensor * require (const std::string & name, const std::vector<int64_t> & shape);
    ggml_tensor * optional(const std::string & name, const std::vector<int64_t> & shape);

    // A small tensor needed on the CPU (e.g. a mel filterbank), read now and
    // converted to float. Counts as used.
    std::vector<float> read_host(const std::string & name, const std::vector<int64_t> & shape);

    // File tensors starting with `prefix` are not needed by the model.
    void ignore_prefix(const std::string & prefix);

    // Check that every file tensor is accounted for, allocate one device buffer,
    // read the data into it. Call once.
    std::unique_ptr<Weights> load();

private:
    const TensorInfo & check(const std::string & name, const std::vector<int64_t> & shape);
    std::string where(const std::string & name) const; // "<file>: tensor '<name>'"

    const ModelLoader &                              file_;
    ggml_backend_dev_t                             device_;
    ggml_context *                                 ctx_ = nullptr;
    std::unordered_map<std::string, size_t>        index_; // name -> file_.tensors() index
    std::vector<bool>                              used_;
    std::vector<std::string>                       ignored_;
    std::vector<std::pair<ggml_tensor *, size_t>>  declared_; // tensor, file_.tensors() index
    bool                                           loaded_ = false;
};

} // namespace vwedjat
