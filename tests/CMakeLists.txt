function(vwedjat_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE vwedjat::vwedjat)
    add_test(NAME ${name} COMMAND ${name} ${ARGN})
endfunction()

vwedjat_test(test_scheduler)
target_include_directories(test_scheduler PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: scheduling/chunked_session.hpp
vwedjat_test(test_pipeline)
target_include_directories(test_pipeline PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: scheduling/chunked_session.hpp
vwedjat_test(test_models "${CMAKE_CURRENT_BINARY_DIR}")
vwedjat_test(test_weights "${CMAKE_CURRENT_BINARY_DIR}")
vwedjat_test(test_metrics "${CMAKE_CURRENT_BINARY_DIR}")
vwedjat_test(test_nemotron)
target_include_directories(test_nemotron PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: models/nemotron_3_5_asr_streaming
if (TARGET vwedjat_serve) # WAV reader for the real-checkpoint transcription
    target_link_libraries(test_nemotron PRIVATE vwedjat_serve)
    target_compile_definitions(test_nemotron PRIVATE VWEDJAT_TEST_HAS_WAV)
endif()
vwedjat_test(test_zipformer)
target_include_directories(test_zipformer PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: models/zipformer_asr_offline
if (TARGET vwedjat_serve) # WAV reader for the real-checkpoint transcriptions
    target_link_libraries(test_zipformer PRIVATE vwedjat_serve)
    target_compile_definitions(test_zipformer PRIVATE VWEDJAT_TEST_HAS_WAV)
endif()
vwedjat_test(test_cohere "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(test_cohere PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: models/cohere_transcribe_2
if (TARGET vwedjat_serve) # WAV reader and JSON for the real-checkpoint transcriptions
    target_link_libraries(test_cohere PRIVATE vwedjat_serve nlohmann_json::nlohmann_json)
    target_compile_definitions(test_cohere PRIVATE VWEDJAT_TEST_HAS_WAV)
endif()
target_include_directories(test_weights PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: core/model_loader.hpp
vwedjat_test(test_graph)
target_include_directories(test_graph PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: core/graph.hpp
vwedjat_test(test_kv_cache)
target_include_directories(test_kv_cache PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: core/kv_cache.hpp
vwedjat_test(test_layers)
target_include_directories(test_layers PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: layers/
vwedjat_test(test_cpu "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(test_cpu PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: core/cpu.hpp

if (TARGET vwedjat_serve) # server-side code: WAV
    add_executable(test_audio test_audio.cpp)
    target_link_libraries(test_audio PRIVATE vwedjat_serve) # carries vwedjat
    target_include_directories(test_audio PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_audio COMMAND test_audio)

    add_executable(test_model_source test_model_source.cpp)
    target_link_libraries(test_model_source PRIVATE vwedjat_serve)
    target_include_directories(test_model_source PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_model_source COMMAND test_model_source)

    add_executable(test_realtime test_realtime.cpp)
    target_link_libraries(test_realtime PRIVATE vwedjat_serve httplib::httplib nlohmann_json::nlohmann_json)
    target_include_directories(test_realtime PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_realtime COMMAND test_realtime)

    add_executable(test_webui test_webui.cpp)
    target_link_libraries(test_webui PRIVATE vwedjat_serve httplib::httplib)
    target_include_directories(test_webui PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_webui COMMAND test_webui)

    add_executable(test_transcription_chunking test_transcription_chunking.cpp)
    target_link_libraries(test_transcription_chunking PRIVATE vwedjat_serve httplib::httplib nlohmann_json::nlohmann_json)
    target_include_directories(test_transcription_chunking PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_transcription_chunking COMMAND test_transcription_chunking)

    add_executable(test_admission test_admission.cpp)
    target_link_libraries(test_admission PRIVATE vwedjat_serve httplib::httplib)
    target_include_directories(test_admission PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_admission COMMAND test_admission)

    add_executable(test_errors test_errors.cpp)
    target_link_libraries(test_errors PRIVATE vwedjat_serve httplib::httplib nlohmann_json::nlohmann_json)
    target_include_directories(test_errors PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_errors COMMAND test_errors)

    add_executable(test_speech test_speech.cpp)
    target_link_libraries(test_speech PRIVATE vwedjat_serve httplib::httplib nlohmann_json::nlohmann_json)
    target_include_directories(test_speech PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_speech COMMAND test_speech)

    add_executable(test_voices test_voices.cpp)
    target_link_libraries(test_voices PRIVATE vwedjat_serve httplib::httplib nlohmann_json::nlohmann_json)
    target_include_directories(test_voices PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_voices COMMAND test_voices)

    add_executable(test_openapi test_openapi.cpp)
    target_link_libraries(test_openapi PRIVATE vwedjat_serve nlohmann_json::nlohmann_json)
    target_include_directories(test_openapi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_openapi COMMAND test_openapi)
endif()

if (TARGET vwedjat-bin)
    add_test(NAME cli_devices COMMAND vwedjat-bin devices)
endif()
