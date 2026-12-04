function(vwedjat_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE vwedjat::vwedjat)
    add_test(NAME ${name} COMMAND ${name} ${ARGN})
endfunction()

vwedjat_test(test_scheduler)
vwedjat_test(test_pipeline)
vwedjat_test(test_models "${CMAKE_CURRENT_BINARY_DIR}")

add_test(NAME cli_devices COMMAND vwedjat-cli devices)
