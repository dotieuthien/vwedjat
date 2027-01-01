#pragma once

// The page GET / serves: src/serve/webui/index.html, embedded at build time
// (cmake/embed.cmake), as llama-server embeds its web UI.

#include <string_view>

namespace vwedjat::serve {

std::string_view webui_page();

} // namespace vwedjat::serve
