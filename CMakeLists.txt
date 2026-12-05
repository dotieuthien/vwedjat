cmake_minimum_required(VERSION 3.21)
project(vwedjat VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# every executable lands in build/<preset>/bin
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(VWEDJAT_BUILD_TOOLS  "vwedjat: build tools/" ON)
option(VWEDJAT_BUILD_SERVER "vwedjat: build the OpenAI-compatible server (vwedjat serve)" ON)
option(VWEDJAT_BUILD_TESTS  "vwedjat: build tests/" ON)

# where ggml comes from, see cmake/ggml.cmake
option(VWEDJAT_USE_SYSTEM_GGML "vwedjat: use an installed libggml" OFF)
set(VWEDJAT_GGML_SOURCE_DIR "" CACHE PATH "vwedjat: local ggml checkout")
set(VWEDJAT_GGML_GIT_TAG "v1.2.0" CACHE STRING "vwedjat: ggml tag to fetch")

# Devices are ggml options, as in llama.cpp:
#   -DGGML_CUDA=ON / -DGGML_METAL=ON / -DGGML_VULKAN=ON / -DGGML_HIP=ON
# CMakePresets.json has a preset for each.

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ggml)
include(json)
if (VWEDJAT_BUILD_SERVER)
    include(httplib)
endif()

add_subdirectory(src)

if (VWEDJAT_BUILD_TOOLS)
    add_subdirectory(tools/cli)
endif()

if (VWEDJAT_BUILD_TESTS)
    include(CTest)
    add_subdirectory(tests)
endif()
