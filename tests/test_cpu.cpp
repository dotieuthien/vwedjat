// CPU count for compute threads (src/core/cpu.hpp): cgroup quotas read from fake
// cgroup trees written here.

#include "core/cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

using namespace vwedjat;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

static void write(const fs::path & file, const std::string & text) {
    fs::create_directories(file.parent_path());
    std::ofstream(file) << text;
}

// A fresh directory holding `proc` (the /proc/self/cgroup text) and a cgroup tree in `sys`.
struct Tree {
    fs::path dir;

    Tree(const fs::path & tmp, const std::string & name, const std::string & proc) : dir(tmp / name) {
        fs::remove_all(dir);
        write(dir / "proc", proc);
        fs::create_directories(dir / "sys");
    }
    void file(const std::string & path, const std::string & text) const { write(dir / "sys" / path, text); }
    int  quota() const { return cgroup_cpu_quota((dir / "sys").string(), (dir / "proc").string()); }
};

static void test_v2(const fs::path & tmp) {
    {
        // a container sees its own cgroup as the root
        Tree t(tmp, "v2_container", "0::/\n");
        t.file("cpu.max", "1600000 100000\n");
        CHECK(t.quota() == 16);
    }
    {
        Tree t(tmp, "v2_unlimited", "0::/\n");
        t.file("cpu.max", "max 100000\n");
        CHECK(t.quota() == 0);
    }
    {
        // 1.5 CPUs: two threads can run, one cannot use the quota
        Tree t(tmp, "v2_fraction", "0::/\n");
        t.file("cpu.max", "150000 100000\n");
        CHECK(t.quota() == 2);
    }
    {
        Tree t(tmp, "v2_small", "0::/\n");
        t.file("cpu.max", "10000 100000\n");
        CHECK(t.quota() == 1);
    }
    {
        // the limit of an ancestor applies; the smallest wins
        Tree t(tmp, "v2_nested", "0::/kubepods/pod1/ctr\n");
        t.file("kubepods/cpu.max", "max 100000\n");
        t.file("kubepods/pod1/cpu.max", "400000 100000\n");
        t.file("kubepods/pod1/ctr/cpu.max", "800000 100000\n");
        CHECK(t.quota() == 4);
    }
    {
        // the path of the host, seen from a container that mounts only its own cgroup
        Tree t(tmp, "v2_foreign_path", "0::/system.slice/docker-abc.scope\n");
        t.file("cpu.max", "200000 100000\n");
        CHECK(t.quota() == 2);
    }
    {
        Tree t(tmp, "v2_garbage", "0::/\n");
        t.file("cpu.max", "lots\n");
        CHECK(t.quota() == 0);
    }
}

static void test_v1(const fs::path & tmp) {
    const std::string proc = "12:memory:/docker/abc\n5:cpu,cpuacct:/docker/abc\n1:name=systemd:/docker/abc\n";
    {
        Tree t(tmp, "v1_container", proc);
        t.file("cpu/cpu.cfs_quota_us", "250000\n");
        t.file("cpu/cpu.cfs_period_us", "100000\n");
        CHECK(t.quota() == 3);
    }
    {
        Tree t(tmp, "v1_host_path", proc);
        t.file("cpu,cpuacct/docker/abc/cpu.cfs_quota_us", "800000\n");
        t.file("cpu,cpuacct/docker/abc/cpu.cfs_period_us", "100000\n");
        CHECK(t.quota() == 8);
    }
    {
        Tree t(tmp, "v1_unlimited", proc);
        t.file("cpu/cpu.cfs_quota_us", "-1\n");
        t.file("cpu/cpu.cfs_period_us", "100000\n");
        CHECK(t.quota() == 0);
    }
    {
        // a line of another controller does not name the cpu cgroup
        Tree t(tmp, "v1_other_controller", "4:cpuset:/limited\n");
        t.file("cpu/limited/cpu.cfs_quota_us", "100000\n");
        t.file("cpu/limited/cpu.cfs_period_us", "100000\n");
        CHECK(t.quota() == 0);
    }
}

static void test_none(const fs::path & tmp) {
    Tree t(tmp, "empty", "");
    CHECK(t.quota() == 0);
    CHECK(cgroup_cpu_quota((tmp / "missing").string(), (tmp / "missing" / "proc").string()) == 0);
}

static void test_effective() {
    const int n  = effective_cpu_count();
    const int hw = int(std::thread::hardware_concurrency());
    std::printf("effective_cpu_count: %d (hardware %d, cgroup quota %d)\n", n, hw, cgroup_cpu_quota());
    CHECK(n >= 1);
    if (hw > 0) CHECK(n <= hw);
    const int quota = cgroup_cpu_quota();
    if (quota > 0) CHECK(n <= quota);
}

int main(int argc, char ** argv) {
    const fs::path tmp = fs::path(argc > 1 ? argv[1] : ".") / "test_cpu_tmp";
    test_v2(tmp);
    test_v1(tmp);
    test_none(tmp);
    test_effective();
    fs::remove_all(tmp);
    std::printf("test_cpu: ok\n");
    return 0;
}
