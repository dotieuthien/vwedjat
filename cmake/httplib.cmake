# cpp-httplib (header-only HTTP server, the one llama-server uses), for tools/server.
# Uses an installed copy when there is one, otherwise fetches the release archive.
# Built without TLS / compression: put a reverse proxy in front for HTTPS.

find_package(httplib 0.26 QUIET)

if (TARGET httplib::httplib)
    return()
endif()

include(FetchContent)
FetchContent_Declare(httplib
    URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.26.0.tar.gz
    URL_HASH SHA256=a66f908f50ccb119769adce44fe1eac75f81b6ffab7c4ac0211bb663ffeb2688
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR do-not-add) # only the header; skip its CMakeLists
FetchContent_MakeAvailable(httplib)

find_package(Threads REQUIRED)
add_library(httplib INTERFACE)
add_library(httplib::httplib ALIAS httplib)
target_include_directories(httplib SYSTEM INTERFACE "${httplib_SOURCE_DIR}")
target_link_libraries(httplib INTERFACE Threads::Threads)
if (WIN32)
    target_link_libraries(httplib INTERFACE ws2_32)
endif()
