#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace vwedjat {

void write_wav(const std::filesystem::path & path, int sample_rate,
               const std::vector<std::int16_t> & samples);

} // namespace vwedjat
