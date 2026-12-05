#pragma once

// ggml devices, for code inside the library (the public part is in <vwedjat/model.hpp>).

#include <ggml-backend.h>

#include <string>

namespace vwedjat {

// The device called `name` as `vwedjat devices` lists it (case ignored).
// An empty name picks the first GPU, then the first integrated GPU, then the CPU.
// Throws std::runtime_error naming the available devices when there is no match.
ggml_backend_dev_t find_device(const std::string & name);

} // namespace vwedjat
