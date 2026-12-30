#include "serve/webui/webui.hpp"

#include <cstddef>

// generated: webui_index.cpp in the build folder
extern const unsigned char vwedjat_webui_index[];
extern const std::size_t   vwedjat_webui_index_size;

namespace vwedjat::serve {

std::string_view webui_page() {
    return {reinterpret_cast<const char *>(vwedjat_webui_index), vwedjat_webui_index_size};
}

} // namespace vwedjat::serve
