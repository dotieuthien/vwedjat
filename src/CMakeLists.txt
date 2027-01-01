add_library(vwedjat STATIC
    core/backend.cpp
    core/cpu.cpp
    core/graph.cpp
    core/kv_cache.cpp
    core/reference_encoder.cpp
    core/speaker_cache.cpp
    core/metrics.cpp
    core/model_loader.cpp
    core/gguf_loader.cpp
    core/safetensors_loader.cpp

    layers/mel.cpp

    scheduling/scheduler.cpp
    scheduling/simple_scheduler.cpp
    scheduling/streaming_simple_scheduler.cpp
    scheduling/session_scheduler.cpp
    scheduling/streaming_vocoder_scheduler.cpp
    scheduling/omni_scheduler.cpp

    pipeline/stage_payload.cpp
    pipeline/stage.cpp
    pipeline/coordinator.cpp
    pipeline/runner.cpp
    pipeline/engine_args.cpp
    pipeline/client.cpp

    models/registry.cpp
    models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.cpp
    models/nemotron_3_5_asr_streaming/features.cpp
    models/nemotron_3_5_asr_streaming/encoder.cpp
    models/nemotron_3_5_asr_streaming/decoder.cpp


    models/zipformer_asr_offline/zipformer_asr_offline.cpp
    models/zipformer_asr_offline/fbank.cpp
    models/zipformer_asr_offline/encoder.cpp
    models/zipformer_asr_offline/decoder.cpp

    models/cohere_transcribe_2/cohere_transcribe_2.cpp
    models/cohere_transcribe_2/fbank.cpp
    models/cohere_transcribe_2/encoder.cpp
    models/cohere_transcribe_2/decoder.cpp
    models/cohere_transcribe_2/slots.cpp
    models/cohere_transcribe_2/tokenizer.cpp

    models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.cpp
    models/cosyvoice_3_tts_streaming/frontend.cpp
    models/cosyvoice_3_tts_streaming/llm.cpp
    models/cosyvoice_3_tts_streaming/flow.cpp
    models/cosyvoice_3_tts_streaming/hift.cpp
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
    target_compile_options(vwedjat PRIVATE -Wall -Wextra -Wpedantic $<$<BOOL:${VWEDJAT_FATAL_WARNINGS}>:-Werror>)
endif()

# OpenAI-compatible server (vwedjat serve), separate so the core library has no HTTP dependency
if (VWEDJAT_BUILD_SERVER)
    add_library(vwedjat_serve STATIC
        serve/launcher.cpp
        serve/model_source.cpp
        serve/served_model.cpp
        serve/admission.cpp

        serve/api/openai_api.cpp
        serve/api/openapi.cpp
        serve/api/protocol.cpp

        serve/audio/audio.cpp
        serve/audio/audio_encoder.cpp
        serve/audio/resampler.cpp

        serve/speech/speech_service.cpp
        serve/speech/speaker_sample_store.cpp
        serve/speech/voice_file.cpp
        serve/speech/sha256.cpp

        serve/transcription/transcription_chunking.cpp
    )
    target_include_directories(vwedjat_serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(vwedjat_serve
        PUBLIC  vwedjat
        PRIVATE httplib::httplib nlohmann_json::nlohmann_json)
    if (VWEDJAT_MP3)
        target_link_libraries(vwedjat_serve PRIVATE vwedjat_mp3lame)
        target_compile_definitions(vwedjat_serve PRIVATE VWEDJAT_HAS_MP3)
    endif()
    if (VWEDJAT_OPUS)
        target_link_libraries(vwedjat_serve PRIVATE vwedjat_opus)
        target_compile_definitions(vwedjat_serve PRIVATE VWEDJAT_HAS_OPUS)
    endif()
    if (NOT MSVC)
        target_compile_options(vwedjat_serve PRIVATE -Wall -Wextra -Wpedantic $<$<BOOL:${VWEDJAT_FATAL_WARNINGS}>:-Werror>)
    endif()

    if (VWEDJAT_HAS_HF) # cmake/httplib.cmake found OpenSSL
        target_compile_definitions(vwedjat_serve PRIVATE VWEDJAT_HAS_HF)
    endif()

    # the page at GET /, embedded in the binary
    set(webui_html ${CMAKE_CURRENT_SOURCE_DIR}/serve/webui/index.html)
    set(webui_cpp  ${CMAKE_CURRENT_BINARY_DIR}/webui_index.cpp)
    add_custom_command(OUTPUT ${webui_cpp}
        COMMAND ${CMAKE_COMMAND} -DIN=${webui_html} -DOUT=${webui_cpp} -DNAME=vwedjat_webui_index
                -P ${PROJECT_SOURCE_DIR}/cmake/embed.cmake
        DEPENDS ${webui_html} ${PROJECT_SOURCE_DIR}/cmake/embed.cmake
        COMMENT "Embedding the web UI")
    target_sources(vwedjat_serve PRIVATE serve/webui/webui.cpp ${webui_cpp})
endif()
