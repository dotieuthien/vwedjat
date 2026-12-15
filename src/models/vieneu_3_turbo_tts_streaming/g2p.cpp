// sea-g2p (https://github.com/pnnbao97/sea-g2p, Apache-2.0): the Vietnamese/English
// normalizer and G2P of the reference, a Rust library with a C ABI. cmake/sea_g2p.cmake
// puts its release build and dictionary next to the binary; it is opened at run time,
// so that a build without it still runs every other model.

#include "models/vieneu_3_turbo_tts_streaming/vieneu_3_turbo_tts_streaming.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace vwedjat::vieneu_3_turbo_tts_streaming {

namespace {

// include/sea_g2p.h, ABI 1
constexpr int kAbiVersion = 1;
struct sea_g2p;
using abi_version_fn = int (*)();
using last_error_fn  = const char * (*)();
using open_fn        = sea_g2p * (*)(const char *);
using close_fn       = void (*)(sea_g2p *);
using string_free_fn = void (*)(char *);
using text_fn        = char * (*)(const sea_g2p *, const char *, int);

#if defined(_WIN32)
const char * kLibrary = "sea_g2p_rs.dll";
#elif defined(__APPLE__)
const char * kLibrary = "@rpath/libsea_g2p_rs.dylib"; // next to the binary, through its rpath
#else
const char * kLibrary = "libsea_g2p_rs.so";           // the binary's RUNPATH is searched
#endif

void * open_library() {
#ifdef _WIN32
    return reinterpret_cast<void *>(LoadLibraryA(kLibrary)); // the binary's folder comes first
#else
    return dlopen(kLibrary, RTLD_NOW | RTLD_LOCAL);
#endif
}

void * symbol(void * lib, const char * name) {
#ifdef _WIN32
    void * s = reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    void * s = dlsym(lib, name);
#endif
    if (!s) throw std::runtime_error(std::string("sea-g2p: ") + kLibrary + " has no symbol " + name);
    return s;
}

// the folder the library was loaded from, where its dictionary is
std::string library_dir(void * lib, void * sym) {
    std::string path;
#ifdef _WIN32
    (void) sym;
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(static_cast<HMODULE>(lib), buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) path.assign(buf, n);
#else
    (void) lib;
    Dl_info info;
    if (dladdr(sym, &info) && info.dli_fname) path = info.dli_fname;
#endif
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

void close_library(void * lib) {
    if (!lib) return;
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(lib));
#else
    dlclose(lib);
#endif
}

} // namespace

struct SeaG2p::Api {
    void *         lib = nullptr;
    last_error_fn  last_error  = nullptr;
    close_fn       close       = nullptr;
    string_free_fn string_free = nullptr;
    void *         phonemize   = nullptr; // text_fn
    void *         normalize   = nullptr; // text_fn
};

SeaG2p::SeaG2p() : api_(std::make_unique<Api>()) {
    api_->lib = open_library();
    if (!api_->lib) {
        throw std::runtime_error(std::string("sea-g2p: cannot open ") + kLibrary +
                                 " next to the binary (a build with -DVWEDJAT_SEA_G2P=ON puts it there)");
    }
    try {
        const auto abi = reinterpret_cast<abi_version_fn>(symbol(api_->lib, "sea_g2p_abi_version"));
        if (abi() != kAbiVersion) {
            throw std::runtime_error("sea-g2p: " + std::string(kLibrary) + " has ABI " + std::to_string(abi()) +
                                     ", this build needs " + std::to_string(kAbiVersion));
        }
        api_->last_error  = reinterpret_cast<last_error_fn>(symbol(api_->lib, "sea_g2p_last_error"));
        api_->close       = reinterpret_cast<close_fn>(symbol(api_->lib, "sea_g2p_close"));
        api_->string_free = reinterpret_cast<string_free_fn>(symbol(api_->lib, "sea_g2p_string_free"));
        api_->phonemize   = symbol(api_->lib, "sea_g2p_phonemize");
        api_->normalize   = symbol(api_->lib, "sea_g2p_normalize");
        const auto open   = reinterpret_cast<open_fn>(symbol(api_->lib, "sea_g2p_open"));

        const char * env = std::getenv("VWEDJAT_SEA_G2P_DICT");
        const std::string dict = env && *env ? env : library_dir(api_->lib, reinterpret_cast<void *>(open)) + "/sea_g2p.bin";
        handle_ = open(dict.c_str());
        if (!handle_) {
            const char * e = api_->last_error();
            throw std::runtime_error("sea-g2p: cannot open the dictionary " + dict + (e ? std::string(": ") + e : ""));
        }
    } catch (...) {
        close_library(api_->lib);
        throw;
    }
}

SeaG2p::~SeaG2p() {
    if (handle_) api_->close(static_cast<sea_g2p *>(handle_));
    close_library(api_->lib);
}

std::string SeaG2p::phonemize(const std::string & text, bool punc_norm) const {
    return run(api_->phonemize, text, punc_norm, "phonemize");
}

std::string SeaG2p::normalize(const std::string & text, bool punc_norm) const {
    return run(api_->normalize, text, punc_norm, "normalize");
}

std::string SeaG2p::run(void * fn, const std::string & text, bool punc_norm, const char * what) const {
    char * out = reinterpret_cast<text_fn>(fn)(static_cast<const sea_g2p *>(handle_), text.c_str(), punc_norm ? 1 : 0);
    if (!out) {
        const char * e = api_->last_error();
        throw std::runtime_error(std::string("sea-g2p: ") + what + " failed" + (e ? std::string(": ") + e : ""));
    }
    std::string result(out);
    api_->string_free(out);
    return result;
}

} // namespace vwedjat::vieneu_3_turbo_tts_streaming
