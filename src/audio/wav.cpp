#include <vwedjat/audio.hpp>

#include <fstream>
#include <limits>
#include <stdexcept>

namespace vwedjat {
namespace {

void write_le(std::ostream & out, std::uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) {
        out.put(static_cast<char>((value >> (i * 8)) & 0xff));
    }
}

} // namespace

void write_wav(const std::filesystem::path & path, int sample_rate,
               const std::vector<std::int16_t> & samples) {
    constexpr auto max_size = std::numeric_limits<std::uint32_t>::max();
    if (sample_rate <= 0 || samples.size() > (max_size - 36) / 2) {
        throw std::invalid_argument("invalid PCM size or sample rate");
    }
    const auto data_bytes = static_cast<std::uint32_t>(samples.size() * 2);
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);

    out.write("RIFF", 4);
    write_le(out, 36 + data_bytes, 4);
    out.write("WAVEfmt ", 8);
    write_le(out, 16, 4);
    write_le(out, 1, 2);
    write_le(out, 1, 2);
    write_le(out, sample_rate, 4);
    write_le(out, static_cast<std::uint32_t>(sample_rate) * 2, 4);
    write_le(out, 2, 2);
    write_le(out, 16, 2);
    out.write("data", 4);
    write_le(out, data_bytes, 4);
    for (const auto sample : samples) {
        write_le(out, static_cast<std::uint16_t>(sample), 2);
    }
    out.close();
}

} // namespace vwedjat
