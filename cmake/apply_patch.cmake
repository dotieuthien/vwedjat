# cmake -DPATCH=<file> -DAPPLY=<bool> -P apply_patch.cmake, in the source directory: apply PATCH
# or take it back. Nothing to do when the sources are that way already: a configure can run it again.

find_package(Git REQUIRED)

execute_process(COMMAND ${GIT_EXECUTABLE} apply --reverse --check ${PATCH} RESULT_VARIABLE not_applied OUTPUT_QUIET ERROR_QUIET)
if (APPLY AND not_applied)
    execute_process(COMMAND ${GIT_EXECUTABLE} apply ${PATCH} RESULT_VARIABLE failed)
elseif (NOT APPLY AND NOT not_applied)
    execute_process(COMMAND ${GIT_EXECUTABLE} apply --reverse ${PATCH} RESULT_VARIABLE failed)
endif()
if (failed)
    message(FATAL_ERROR "vwedjat: cannot change the sources by ${PATCH}; delete the build directory's _deps and configure again")
endif()
