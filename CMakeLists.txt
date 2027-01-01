cmake_minimum_required(VERSION 3.24) # FetchContent DOWNLOAD_EXTRACT_TIMESTAMP
project(vwedjat VERSION 0.0.3 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# every executable lands in build/<preset>/bin, and so do ggml's shared libraries: a
# release package is that folder, and ggml looks for its backends next to the binary
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# the commit, for `vwedjat --version`
set(VWEDJAT_COMMIT "unknown")
find_package(Git QUIET)
if (GIT_FOUND)
    execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                    OUTPUT_VARIABLE git_commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE git_result)
    if (git_result EQUAL 0 AND git_commit)
        set(VWEDJAT_COMMIT "${git_commit}")
    endif()
endif()

# the tools and tests are built by default only when vwedjat is the project being
# built, not when another project adds it with add_subdirectory
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(VWEDJAT_STANDALONE ON)
else()
    set(VWEDJAT_STANDALONE OFF)
endif()

option(VWEDJAT_BUILD_TOOLS  "vwedjat: build tools/" ${VWEDJAT_STANDALONE})
option(VWEDJAT_BUILD_SERVER "vwedjat: build the OpenAI-compatible server (vwedjat serve)" ON)
option(VWEDJAT_HF_DOWNLOAD "vwedjat: --model downloads Hugging Face repos (needs OpenSSL 3)" ON)
option(VWEDJAT_BUILD_TESTS  "vwedjat: build tests/" ${VWEDJAT_STANDALONE})
option(VWEDJAT_FATAL_WARNINGS "vwedjat: warnings in vwedjat's code are errors (the release builds)" OFF)

# where ggml comes from, see cmake/ggml.cmake
option(VWEDJAT_USE_SYSTEM_GGML "vwedjat: use an installed libggml" OFF)
set(VWEDJAT_GGML_SOURCE_DIR "" CACHE PATH "vwedjat: local ggml checkout")
set(VWEDJAT_GGML_GIT_TAG "v1.2.0" CACHE STRING "vwedjat: ggml tag to fetch")
option(VWEDJAT_GGML_CUDA_PATCH "vwedjat: faster CUDA attention and feed-forwards in the fetched ggml v1.2.0" ON)

# Devices are ggml options, as in llama.cpp:
#   -DGGML_CUDA=ON / -DGGML_METAL=ON   (supported devices: CPU, CUDA, Metal)
# CMakePresets.json has a preset for each.

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ggml)
include(json)
if (VWEDJAT_BUILD_SERVER)
    include(httplib)
    include(codecs)
endif()

add_subdirectory(src)

if (VWEDJAT_BUILD_TOOLS)
    add_subdirectory(tools/cli)
endif()

if (VWEDJAT_BUILD_TESTS)
    include(CTest)
    add_subdirectory(tests)
endif()
