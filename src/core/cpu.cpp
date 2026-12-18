#include "core/cpu.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace vwedjat {

namespace fs = std::filesystem;

namespace {

// quota / period rounded up, or 0 when either is not a positive number ("max", -1)
int quota_cpus(const std::string & quota, const std::string & period) {
    try {
        const long long q = std::stoll(quota), p = std::stoll(period);
        if (q <= 0 || p <= 0) return 0;
        return int(std::max<long long>(1, (q + p - 1) / p));
    } catch (const std::exception &) {
        return 0;
    }
}

bool read_words(const fs::path & file, std::string & a, std::string * b = nullptr) {
    std::ifstream in(file);
    if (!in) return false;
    if (!(in >> a)) return false;
    return !b || bool(in >> *b);
}

// `dir` and its ancestors up to `root`, `dir` first. A limit on any of them applies.
std::vector<fs::path> up_to_root(const fs::path & root, const std::string & relative) {
    std::vector<fs::path> dirs;
    fs::path rel = fs::path(relative).relative_path(); // "/kubepods/pod1" -> "kubepods/pod1"
    for (;;) {
        dirs.push_back(rel.empty() ? root : root / rel);
        if (rel.empty()) break;
        rel = rel.parent_path();
    }
    return dirs;
}

void keep_min(int & best, int n) {
    if (n > 0 && (best == 0 || n < best)) best = n;
}

} // namespace

int cgroup_cpu_quota(const std::string & cgroup_root, const std::string & proc_self_cgroup) {
    // /proc/self/cgroup: "0::<path>" for cgroup v2, "<id>:<controllers>:<path>" for v1
    std::string v2_path, v1_path;
    bool has_v2 = false, has_v1 = false;
    std::ifstream in(proc_self_cgroup);
    for (std::string line; std::getline(in, line);) {
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string controllers = line.substr(a + 1, b - a - 1);
        if (controllers.empty()) {
            v2_path = line.substr(b + 1);
            has_v2  = true;
            continue;
        }
        std::stringstream names(controllers);
        for (std::string name; std::getline(names, name, ',');) {
            if (name == "cpu") {
                v1_path = line.substr(b + 1);
                has_v1  = true;
            }
        }
    }

    const fs::path root(cgroup_root);
    int best = 0;
    if (has_v2) {
        for (const fs::path & dir : up_to_root(root, v2_path)) {
            std::string quota, period;
            if (read_words(dir / "cpu.max", quota, &period)) keep_min(best, quota_cpus(quota, period));
        }
    }
    if (best == 0 && has_v1) {
        // The cpu controller is mounted at <root>/cpu (often a link to cpu,cpuacct). Inside
        // a container the path of /proc/self/cgroup may not exist under the mount, which
        // then shows the container's own cgroup at its top: the walk up ends there.
        for (const fs::path & mount : {root / "cpu", root / "cpu,cpuacct", root}) {
            for (const fs::path & dir : up_to_root(mount, v1_path)) {
                std::string quota, period;
                if (read_words(dir / "cpu.cfs_quota_us", quota) && read_words(dir / "cpu.cfs_period_us", period)) {
                    keep_min(best, quota_cpus(quota, period));
                }
            }
            if (best > 0) break;
        }
    }
    return best;
}

int effective_cpu_count() {
    int n = int(std::thread::hardware_concurrency());
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) > 0) {
        n = n > 0 ? std::min(n, int(CPU_COUNT(&set))) : int(CPU_COUNT(&set));
    }
#endif
    if (n <= 0) n = 4; // unknown: a guess that is rarely too many
    const int quota = cgroup_cpu_quota();
    if (quota > 0) n = std::min(n, quota);
    return std::max(n, 1);
}

} // namespace vwedjat
