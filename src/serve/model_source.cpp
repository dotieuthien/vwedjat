// --model: a local path, or a Hugging Face repo downloaded once.

#include "serve/model_source.hpp"

#ifdef VWEDJAT_HAS_HF
#include <httplib.h>
#include <nlohmann/json.hpp>
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <stdexcept>

namespace fs = std::filesystem;

namespace vwedjat::serve {

namespace {

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

std::string base_name(const std::string & path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// model weights, not the imatrix or projector files some GGUF repos also carry
bool is_model_gguf(const std::string & path) {
    const std::string name = lower(base_name(path));
    return ends_with(name, ".gguf") && name.find("imatrix") == std::string::npos &&
           name.find("mmproj") == std::string::npos;
}

// "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf" -> "q8_0", "Qwen3-0.6B-Q4_K_M.gguf" -> "q4_k_m"
std::string quant_of(const std::string & path) {
    std::string stem = lower(base_name(path));
    stem = stem.substr(0, stem.size() - 5);
    const size_t cut = stem.find_last_of(".-");
    return cut == std::string::npos ? stem : stem.substr(cut + 1);
}

// files of a safetensors model folder, top level only: weights, configs and tokenizer
bool is_safetensors_side(const std::string & path) {
    if (path.find('/') != std::string::npos) return false;
    const std::string name = lower(path);
    return ends_with(name, ".safetensors") || ends_with(name, ".safetensors.index.json") || name == "config.json" ||
           name == "processor_config.json" || name == "preprocessor_config.json" ||
           ends_with(name, ".model") || (name.rfind("tokenizer", 0) == 0 && ends_with(name, ".json")) ||
           name == "tokens.txt" || name == "vocab.json";
}

bool has_safetensors(const std::vector<HfFile> & files) {
    bool weights = false, config = false;
    for (const auto & f : files) {
        if (!is_safetensors_side(f.path)) continue;
        weights |= ends_with(lower(f.path), ".safetensors");
        config  |= f.path == "config.json";
    }
    return weights && config;
}

std::string join(const std::vector<std::string> & items) {
    std::string out;
    for (const auto & s : items) out += (out.empty() ? "" : ", ") + s;
    return out;
}

std::string quants_of(const std::vector<HfFile> & ggufs) {
    std::vector<std::string> quants;
    for (const auto & f : ggufs) quants.push_back(quant_of(f.path));
    return join(quants);
}

} // namespace

std::pair<std::string, std::string> split_quant_tag(const std::string & model) {
    static const std::regex tagged(R"(^([A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+):([A-Za-z0-9_]+)$)");
    std::smatch m;
    if (std::regex_match(model, m, tagged)) return {m[1].str(), m[2].str()};
    return {model, ""};
}

bool is_hf_repo(const std::string & model) {
    static const std::regex repo(R"(^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+(:[A-Za-z0-9_]+)?$)");
    if (!std::regex_match(model, repo)) return false;
    std::error_code ec;
    if (fs::exists(model, ec)) return false; // a local "dir/file" wins
    const std::string name = lower(split_quant_tag(model).first);
    if (ends_with(name, ".gguf") || ends_with(name, ".safetensors")) return false; // a file, even if missing
    return !fs::exists(split_quant_tag(model).first, ec);
}

HfPlan plan_hf_download(const std::vector<HfFile> & repo_files, const ModelSource & src) {
    const auto [repo, quant] = split_quant_tag(src.model);
    std::vector<HfFile> ggufs;
    for (const auto & f : repo_files) {
        if (is_model_gguf(f.path)) ggufs.push_back(f);
    }
    const bool safetensors = has_safetensors(repo_files);

    std::string format = lower(src.load_format);
    if ((format.empty() || format == "auto") && !quant.empty()) format = "gguf"; // repo:QUANT names a GGUF file
    if (format.empty() || format == "auto") {
        if (!ggufs.empty() && safetensors) {
            throw std::invalid_argument(repo + " has GGUF and safetensors files: add --load-format gguf or --load-format safetensors");
        }
        if (!ggufs.empty())   format = "gguf";
        else if (safetensors) format = "safetensors";
        else throw std::invalid_argument(repo + " has nothing vwedjat can load (no .gguf, no config.json + .safetensors)");
    }

    HfPlan plan;
    if (format == "safetensors") {
        if (!safetensors) throw std::invalid_argument(repo + " has no config.json + .safetensors");
        if (!quant.empty()) throw std::invalid_argument(src.model + ": a :" + quant + " tag picks a GGUF file, and --load-format is safetensors");
        for (const auto & f : repo_files) {
            if (is_safetensors_side(f.path)) plan.files.push_back(f);
        }
        return plan;
    }
    if (format != "gguf") throw std::invalid_argument("--load-format is auto, gguf or safetensors, not " + src.load_format);
    if (ggufs.empty()) {
        throw std::invalid_argument(repo + " has no GGUF file" + (quant.empty() ? "" : " for the :" + quant + " tag"));
    }

    std::vector<HfFile> matches;
    if (quant.empty()) {
        if (ggufs.size() > 1) {
            throw std::invalid_argument(repo + " has several GGUF files: pick one with " + repo + ":QUANT (" +
                                        quants_of(ggufs) + ")");
        }
        matches = ggufs;
    } else {
        std::string escaped; // a quant is [A-Za-z0-9_]; escape anything else
        for (char c : quant) {
            if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') escaped += '\\';
            escaped += c;
        }
        const std::regex token("(^|[-./])" + escaped + "[.-]", std::regex::icase);
        for (const auto & f : ggufs) {
            if (std::regex_search(f.path, token)) matches.push_back(f);
        }
        if (matches.empty()) {
            throw std::invalid_argument(repo + " has no GGUF file for :" + quant + " (it has " + quants_of(ggufs) + ")");
        }
    }
    static const std::regex split(R"(-\d{5}-of-\d{5}\.gguf$)", std::regex::icase);
    if (std::regex_search(matches.front().path, split)) {
        throw std::invalid_argument(matches.front().path + " is split in several files; merge it with gguf-split first");
    }
    if (matches.size() > 1) {
        std::vector<std::string> names;
        for (const auto & f : matches) names.push_back(f.path);
        throw std::invalid_argument(":" + quant + " matches several files of " + repo + ": " + join(names));
    }
    plan.files = matches;
    plan.load  = matches.front().path;
    // Some GGUF models keep their encoder in mmproj-<filename> beside the
    // decoder. Never guess a companion from another directory or quantization.
    const std::string name = base_name(plan.load);
    const std::string encoder = plan.load.substr(0, plan.load.size() - name.size()) + "mmproj-" + name;
    for (const auto & f : repo_files) {
        if (f.path == encoder) {
            plan.files.push_back(f);
            break;
        }
    }
    return plan;
}

std::string default_download_dir() {
    auto env = [](const char * name) -> std::string {
        const char * v = std::getenv(name);
        return v && *v ? v : "";
    };
    if (std::string dir = env("HF_HUB_CACHE"); !dir.empty()) return dir;
    if (std::string home = env("HF_HOME"); !home.empty()) return (fs::path(home) / "hub").string();
    if (std::string xdg = env("XDG_CACHE_HOME"); !xdg.empty()) return (fs::path(xdg) / "huggingface" / "hub").string();
#ifdef _WIN32
    std::string home = env("USERPROFILE");
#else
    std::string home = env("HOME");
#endif
    return (fs::path(home.empty() ? "." : home) / ".cache" / "huggingface" / "hub").string();
}

std::string hf_repo_dir(const std::string & cache, const std::string & repo) {
    std::string name = "models--" + repo;
    for (size_t at = name.find('/'); at != std::string::npos; at = name.find('/', at)) name.replace(at, 1, "--");
    return (fs::path(cache) / name).string();
}

// --load-format on a local path would be silently ignored, so it is refused
static void check_local(const ModelSource & src) {
    if (!src.load_format.empty() && lower(src.load_format) != "auto") {
        throw std::invalid_argument("--load-format picks files of a Hugging Face repo; " + src.model + " is a local path");
    }
}

#ifdef VWEDJAT_HAS_HF

namespace {

const char * kHost = "https://huggingface.co";

// The certificates to trust. A release binary carries an OpenSSL built on one Linux
// distribution, whose default path may not exist on another: the bundle is looked up
// where the common distributions keep it, unless SSL_CERT_FILE names one.
const char * ca_bundle() {
#ifdef __linux__
    if (std::getenv("SSL_CERT_FILE")) return nullptr;
    static const char * const paths[] = {
        "/etc/ssl/certs/ca-certificates.crt",                // Debian, Ubuntu, Arch, Alpine
        "/etc/pki/tls/certs/ca-bundle.crt",                  // Fedora, RHEL
        "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", // RHEL, CentOS
        "/etc/ssl/ca-bundle.pem",                            // openSUSE
        "/etc/ssl/cert.pem",                                 // Alpine
    };
    std::error_code ec;
    for (const char * p : paths) {
        if (fs::exists(p, ec)) return p;
    }
#endif
    return nullptr;
}

// GET `url` (absolute, or a path on huggingface.co), following redirects here rather
// than in httplib: the file storage URLs are signed, and httplib re-encodes the URL it
// is redirected to, which breaks the signature (HTTP 403). HF_TOKEN goes to
// huggingface.co only, never to the storage it redirects to.
httplib::Result get(std::string url, const httplib::ContentReceiver & receive,
                    const httplib::DownloadProgress & progress = nullptr) {
    static const std::regex absolute(R"(^(https?://[^/]+)(/.*)?$)");
    std::string base = kHost;
    for (int hop = 0;; ++hop) {
        std::smatch m;
        if (std::regex_match(url, m, absolute)) {
            base = m[1].str();
            url  = m[2].matched ? m[2].str() : "/";
        }
        httplib::Client cli(base);
        if (const char * ca = ca_bundle()) cli.set_ca_cert_path(ca);
        cli.set_path_encode(false); // send the URL exactly as given
        cli.set_read_timeout(60, 0);
        httplib::Headers headers{{"User-Agent", "vwedjat"}};
        const char * token = std::getenv("HF_TOKEN");
        if (base == kHost && token && *token) headers.emplace("Authorization", std::string("Bearer ") + token);

        bool redirect = false;
        httplib::Result res = cli.Get(
            url, headers,
            [&](const httplib::Response & r) {
                redirect = r.status >= 300 && r.status < 400 && r.has_header("Location");
                return true;
            },
            [&](const char * data, size_t n) { return redirect || receive(data, n); },
            [&](size_t current, size_t total) { return redirect || !progress || progress(current, total); });
        if (!res || !redirect) return res;
        if (hop == 10) throw std::runtime_error("too many redirects from " + base + url);
        url = res->get_header_value("Location");
    }
}

// the commit a branch, tag or commit names
std::string resolve_commit(const std::string & repo, const std::string & revision) {
    std::string body;
    const auto res = get("/api/models/" + repo + "/revision/" + revision, [&](const char * data, size_t n) {
        body.append(data, n);
        return true;
    });
    if (!res) throw std::runtime_error("cannot reach huggingface.co: " + httplib::to_string(res.error()));
    if (res->status == 401 || res->status == 404) {
        throw std::runtime_error(repo + " (" + revision + ") not found on Hugging Face, or private: set HF_TOKEN");
    }
    if (res->status != 200) {
        throw std::runtime_error("looking up " + repo + " (" + revision + "): HTTP " + std::to_string(res->status));
    }
    const std::string sha = nlohmann::json::parse(body).value("sha", "");
    if (sha.empty()) throw std::runtime_error("looking up " + repo + " (" + revision + "): no commit in the answer");
    return sha;
}

std::vector<HfFile> list_repo(const std::string & repo, const std::string & revision) {
    std::string body;
    const auto res = get("/api/models/" + repo + "/tree/" + revision + "?recursive=true", [&](const char * data, size_t n) {
        body.append(data, n);
        return true;
    });
    if (!res) throw std::runtime_error("cannot reach huggingface.co: " + httplib::to_string(res.error()));
    if (res->status == 401 || res->status == 404) {
        throw std::runtime_error(repo + " (" + revision + ") not found on Hugging Face, or private: set HF_TOKEN");
    }
    if (res->status != 200) {
        throw std::runtime_error("listing " + repo + ": HTTP " + std::to_string(res->status));
    }
    std::vector<HfFile> files;
    for (const auto & item : nlohmann::json::parse(body)) {
        if (item.value("type", "") != "file") continue;
        HfFile f;
        f.path = item.value("path", "");
        f.size = item.contains("lfs") ? item["lfs"].value("size", uint64_t(0)) : item.value("size", uint64_t(0));
        files.push_back(f);
    }
    return files;
}

void download(const std::string & repo, const std::string & revision, const HfFile & file, const fs::path & dest) {
    std::error_code ec;
    if (fs::exists(dest, ec) && fs::file_size(dest, ec) == file.size) return; // done before

    fs::create_directories(dest.parent_path());
    const fs::path part = dest.string() + ".part";
    std::unique_ptr<FILE, int (*)(FILE *)> out(std::fopen(part.string().c_str(), "wb"), &std::fclose);
    if (!out) throw std::runtime_error("cannot write " + part.string());

    std::fprintf(stderr, "downloading %s/%s (%.1f MB)\n", repo.c_str(), file.path.c_str(), double(file.size) / 1e6);
    int last = -1;
    const auto res = get(
        "/" + repo + "/resolve/" + revision + "/" + file.path,
        [&](const char * data, size_t n) { return std::fwrite(data, 1, n, out.get()) == n; },
        [&](size_t current, size_t total) {
            const int pct = total ? int(100 * current / total) : 0;
            if (pct / 10 != last / 10) std::fprintf(stderr, "  %3d%%\n", pct);
            last = pct;
            return true;
        });
    out.reset();
    if (!res || res->status != 200) {
        fs::remove(part, ec);
        throw std::runtime_error("downloading " + repo + "/" + file.path + ": " +
                                 (res ? "HTTP " + std::to_string(res->status) : httplib::to_string(res.error())));
    }
    if (file.size && fs::file_size(part) != file.size) {
        fs::remove(part, ec);
        throw std::runtime_error(repo + "/" + file.path + ": downloaded " + std::to_string(fs::file_size(part)) +
                                 " bytes, expected " + std::to_string(file.size));
    }
    fs::rename(part, dest);
}

} // namespace

std::string resolve_model_path(const ModelSource & src, const std::string & revision,
                               const std::string & download_dir) {
    if (!is_hf_repo(src.model)) {
        check_local(src);
        return src.model;
    }
    const std::string id     = split_quant_tag(src.model).first; // the repo, without its :QUANT tag
    const std::string commit = resolve_commit(id, revision);
    const HfPlan      plan   = plan_hf_download(list_repo(id, commit), src);
    const fs::path    repo   = hf_repo_dir(download_dir.empty() ? default_download_dir() : download_dir, id);
    const fs::path    dir    = repo / "snapshots" / commit;
    for (const auto & f : plan.files) download(id, commit, f, dir / f.path);
    if (revision != commit) { // a branch or tag: which commit it was, as huggingface_hub records it
        fs::create_directories(repo / "refs");
        std::ofstream(repo / "refs" / revision, std::ios::binary) << commit;
    }
    return (plan.load.empty() ? dir : dir / plan.load).string();
}

#else

std::string resolve_model_path(const ModelSource & src, const std::string &, const std::string &) {
    if (is_hf_repo(src.model)) {
        throw std::runtime_error(src.model + " is a Hugging Face repo, but this build cannot download "
                                 "(built without OpenSSL); download it and pass the local path");
    }
    check_local(src);
    return src.model;
}

#endif

} // namespace vwedjat::serve
