add_executable(vwedjat-bin main.cpp)
set_target_properties(vwedjat-bin PROPERTIES OUTPUT_NAME vwedjat)
if (TARGET vwedjat_serve)
    target_link_libraries(vwedjat-bin PRIVATE vwedjat_serve) # carries vwedjat
    target_compile_definitions(vwedjat-bin PRIVATE VWEDJAT_HAS_SERVER)
    target_sources(vwedjat-bin PRIVATE bench.cpp)                             # reads WAV like the server
    target_include_directories(vwedjat-bin PRIVATE ${PROJECT_SOURCE_DIR}/src) # serve/audio/audio.hpp
else()
    target_link_libraries(vwedjat-bin PRIVATE vwedjat::vwedjat)
endif()
target_compile_definitions(vwedjat-bin PRIVATE VWEDJAT_VERSION="${PROJECT_VERSION}" VWEDJAT_COMMIT="${VWEDJAT_COMMIT}")
