add_executable(vwedjat-bin main.cpp)
set_target_properties(vwedjat-bin PROPERTIES OUTPUT_NAME vwedjat)
if (TARGET vwedjat_serve)
    target_link_libraries(vwedjat-bin PRIVATE vwedjat_serve) # carries vwedjat
    target_compile_definitions(vwedjat-bin PRIVATE VWEDJAT_HAS_SERVER)
else()
    target_link_libraries(vwedjat-bin PRIVATE vwedjat::vwedjat)
endif()
