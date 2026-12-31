# Resolve the ggml target, in order:
#   1. VWEDJAT_USE_SYSTEM_GGML=ON      -> find_package(ggml)
#   2. a parent project already added ggml
#   3. VWEDJAT_GGML_SOURCE_DIR         -> local checkout
#   4. ./ggml (submodule / vendored copy, the llama.cpp layout)
#   5. FetchContent at VWEDJAT_GGML_GIT_TAG

if (VWEDJAT_USE_SYSTEM_GGML)
    message(STATUS "vwedjat: using system libggml")
    find_package(ggml REQUIRED)
    if (NOT TARGET ggml)
        add_library(ggml ALIAS ggml::ggml)
    endif()
    return()
endif()

if (TARGET ggml)
    return()
endif()

set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
# Our graphs are thousands of small operations: launching them one by one costs more than
# computing them. A CUDA graph replays a whole graph at once. -DGGML_CUDA_GRAPHS=OFF turns it off.
set(GGML_CUDA_GRAPHS_DEFAULT ON)

if (VWEDJAT_GGML_SOURCE_DIR)
    message(STATUS "vwedjat: ggml from ${VWEDJAT_GGML_SOURCE_DIR}")
    add_subdirectory("${VWEDJAT_GGML_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)
elseif (EXISTS "${PROJECT_SOURCE_DIR}/ggml/CMakeLists.txt")
    message(STATUS "vwedjat: ggml from ./ggml")
    add_subdirectory("${PROJECT_SOURCE_DIR}/ggml" "${PROJECT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)
else()
    message(STATUS "vwedjat: fetching ggml ${VWEDJAT_GGML_GIT_TAG}")
    include(FetchContent)
    # Only the copy fetched here is patched, never a checkout of the user's; for another
    # version of ggml the patch has to be written again.
    set(ggml_patch "")
    if (GGML_CUDA AND VWEDJAT_GGML_GIT_TAG STREQUAL "v1.2.0")
        set(ggml_patch PATCH_COMMAND ${CMAKE_COMMAND}
            -DPATCH=${PROJECT_SOURCE_DIR}/cmake/patches/ggml-cuda-v1.2.0.patch -DAPPLY=${VWEDJAT_GGML_CUDA_PATCH}
            -P ${PROJECT_SOURCE_DIR}/cmake/apply_patch.cmake)
    elseif (GGML_CUDA AND VWEDJAT_GGML_CUDA_PATCH)
        message(STATUS "vwedjat: no CUDA patch for ggml ${VWEDJAT_GGML_GIT_TAG}")
    endif()
    FetchContent_Declare(ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG        ${VWEDJAT_GGML_GIT_TAG}
        GIT_SHALLOW    TRUE
        ${ggml_patch}
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(ggml)
endif()
