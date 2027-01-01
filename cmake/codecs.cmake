# Compressed audio for /v1/audio/speech, off by default: each needs a library installed on
# the system (Debian: libmp3lame-dev, libopus-dev; Homebrew: lame, opus). They are linked,
# not vendored: LAME is LGPL.

option(VWEDJAT_MP3  "vwedjat: response_format mp3 (needs libmp3lame)" OFF)
option(VWEDJAT_OPUS "vwedjat: response_format opus (needs libopus)" OFF)

# an imported target `name` for `header` and `library`, or a configure error that says what to do
function(vwedjat_find_codec name header library option)
    find_path(${name}_INCLUDE_DIR ${header})
    find_library(${name}_LIBRARY NAMES ${library})
    if (NOT ${name}_INCLUDE_DIR OR NOT ${name}_LIBRARY)
        message(FATAL_ERROR "${option}=ON needs ${header} and lib${library}: install them, or set ${option}=OFF")
    endif()
    add_library(${name} UNKNOWN IMPORTED GLOBAL)
    set_target_properties(${name} PROPERTIES
        IMPORTED_LOCATION "${${name}_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${${name}_INCLUDE_DIR}")
endfunction()

if (VWEDJAT_MP3)
    vwedjat_find_codec(vwedjat_mp3lame lame/lame.h mp3lame VWEDJAT_MP3)
endif()
if (VWEDJAT_OPUS)
    vwedjat_find_codec(vwedjat_opus opus/opus.h opus VWEDJAT_OPUS)
endif()
