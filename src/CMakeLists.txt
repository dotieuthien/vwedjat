add_library(vwedjat STATIC
    core/backend.cpp
    core/model_file.cpp
    core/gguf_file.cpp
    core/safetensors_file.cpp
    audio/wav.cpp

    scheduling/scheduler.cpp
    scheduling/fifo_scheduler.cpp
    scheduling/stream_scheduler.cpp
    scheduling/continuous_scheduler.cpp
    scheduling/vocoder_stream_scheduler.cpp

    pipeline/stage.cpp
    pipeline/pipeline.cpp

    models/registry.cpp
    models/nemotron_asr/nemotron_asr.cpp
    models/nemotron_asr/encoder.cpp
    models/nemotron_asr/decoder.cpp

    models/cosyvoice3/cosyvoice3.cpp
    models/cosyvoice3/frontend.cpp
    models/cosyvoice3/llm.cpp
    models/cosyvoice3/flow.cpp
    models/cosyvoice3/hift.cpp
)
add_library(vwedjat::vwedjat ALIAS vwedjat)

target_include_directories(vwedjat
    PUBLIC  ${PROJECT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vwedjat
    PUBLIC  ggml
    PRIVATE nlohmann_json::nlohmann_json)

if (NOT MSVC)
    target_compile_options(vwedjat PRIVATE -Wall -Wextra -Wpedantic)
endif()
