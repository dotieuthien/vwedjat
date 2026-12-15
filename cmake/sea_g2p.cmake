# sea-g2p (https://github.com/pnnbao97/sea-g2p, Apache-2.0): VieNeu-TTS's text to
# phonemes, a Rust library with a C ABI (include/sea_g2p.h). Its release build for this
# platform and its dictionary go next to the binary; the model opens them at run time
# (src/models/vieneu_3_turbo_tts_streaming/g2p.cpp), so that every other model runs
# without them.

option(VWEDJAT_SEA_G2P "vwedjat: download sea-g2p (VieNeu-TTS text to phonemes, 63 MB) next to the binary" OFF)
set(VWEDJAT_SEA_G2P_VERSION "0.11.0")

if (NOT VWEDJAT_SEA_G2P)
    return()
endif()

set(sea_lib "")
if (APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(sea_asset "libsea_g2p_rs-macos-aarch64.dylib")
    set(sea_lib   "libsea_g2p_rs.dylib")
    set(sea_hash  "42c2560aab25184f2c3219b8c502a7cb08d1d9d3c8240fcf5fb8814ebd51d833")
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(sea_asset "libsea_g2p_rs-linux-x86_64.so")
    set(sea_lib   "libsea_g2p_rs.so")
    set(sea_hash  "3eeb4ee404a20c9b7b12169275bde475730ec863e6ea4c1bbd9a9b215f33fb77")
elseif (WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(sea_asset "sea_g2p_rs-windows-x86_64.dll")
    set(sea_lib   "sea_g2p_rs.dll")
    set(sea_hash  "4be75bd0b3a1ae7101dc6005928fa19125f2df88688db3c25338ab498d04a2ae")
endif()
if (NOT sea_lib)
    message(STATUS "vwedjat: sea-g2p has no build for ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}; VieNeu-TTS will not run")
    return()
endif()

function(vwedjat_sea_g2p_download asset dest hash)
    if (EXISTS "${dest}")
        file(SHA256 "${dest}" have)
        if (have STREQUAL hash)
            return()
        endif()
    endif()
    message(STATUS "vwedjat: downloading sea-g2p ${VWEDJAT_SEA_G2P_VERSION} ${asset}")
    file(DOWNLOAD "https://github.com/pnnbao97/sea-g2p/releases/download/v${VWEDJAT_SEA_G2P_VERSION}/${asset}" "${dest}"
         EXPECTED_HASH SHA256=${hash} TLS_VERIFY ON STATUS st)
    list(GET st 0 code)
    if (NOT code EQUAL 0)
        message(FATAL_ERROR "vwedjat: cannot download sea-g2p ${asset}: ${st} (or configure with -DVWEDJAT_SEA_G2P=OFF)")
    endif()
endfunction()

vwedjat_sea_g2p_download("${sea_asset}" "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${sea_lib}" "${sea_hash}")
vwedjat_sea_g2p_download("sea_g2p.bin" "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/sea_g2p.bin"
                         "4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096")
set(VWEDJAT_HAS_SEA_G2P ON)
