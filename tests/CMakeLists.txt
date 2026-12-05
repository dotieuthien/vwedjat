function(vwedjat_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE vwedjat::vwedjat)
    add_test(NAME ${name} COMMAND ${name} ${ARGN})
endfunction()

vwedjat_test(test_scheduler)
vwedjat_test(test_pipeline)
vwedjat_test(test_models "${CMAKE_CURRENT_BINARY_DIR}")
vwedjat_test(test_weights "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(test_weights PRIVATE ${PROJECT_SOURCE_DIR}/src) # internal: core/model_loader.hpp

if (TARGET vwedjat_serve) # server-side code: WAV
    add_executable(test_audio test_audio.cpp)
    target_link_libraries(test_audio PRIVATE vwedjat_serve) # carries vwedjat
    target_include_directories(test_audio PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test_audio COMMAND test_audio)
endif()

if (TARGET vwedjat-bin)
    add_test(NAME cli_devices COMMAND vwedjat-bin devices)
endif()
