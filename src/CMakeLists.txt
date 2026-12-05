add_library(vwedjat STATIC
    core/backend.cpp
    core/model_loader.cpp
    core/gguf_loader.cpp
    core/safetensors_loader.cpp
    core/weights.cpp

    scheduling/scheduler.cpp
    scheduling/simple_scheduler.cpp
    scheduling/session_scheduler.cpp
    scheduling/omni_scheduler.cpp
    scheduling/streaming_vocoder_scheduler.cpp

    pipeline/stage_payload.cpp
    pipeline/stage.cpp
    pipeline/coordinator.cpp
    pipeline/runner.cpp
    pipeline/client.cpp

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

find_package(Threads REQUIRED)
target_include_directories(vwedjat
    PUBLIC  ${PROJECT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vwedjat
    PUBLIC  ggml Threads::Threads
    PRIVATE nlohmann_json::nlohmann_json)

if (NOT MSVC)
    target_compile_options(vwedjat PRIVATE -Wall -Wextra -Wpedantic)
endif()

# OpenAI-compatible server (vwedjat serve), separate so the core library has no HTTP dependency
if (VWEDJAT_BUILD_SERVER)
    add_library(vwedjat_serve STATIC
        serve/launcher.cpp
        serve/openai_api.cpp
        serve/protocol.cpp
        serve/audio.cpp
    )
    target_include_directories(vwedjat_serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(vwedjat_serve
        PUBLIC  vwedjat
        PRIVATE httplib::httplib nlohmann_json::nlohmann_json)
    if (NOT MSVC)
        target_compile_options(vwedjat_serve PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()
