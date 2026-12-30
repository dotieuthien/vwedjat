#pragma once

#include <string>

namespace vwedjat {

// SHA-256 (FIPS 180-4) in hex. OpenSSL is optional in this build, so it is not used for it.
std::string sha256_hex(const std::string & bytes);

} // namespace vwedjat
