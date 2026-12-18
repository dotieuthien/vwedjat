#pragma once

// How many CPUs this process may really use. In a container the machine's core count
// is the wrong answer: a pod limited to 16 CPUs on a 128-thread host that starts 128
// compute threads spends its quota on context switches.

#include <string>

namespace vwedjat {

// The CPU quota of this process's cgroup as a number of CPUs, rounded up, or 0 when
// there is none (no cgroup, no limit, not Linux). Reads cgroup v2 (`cpu.max`) and v1
// (`cpu.cfs_quota_us` / `cpu.cfs_period_us`) of the process's cgroup and of its
// ancestors, and returns the smallest. The arguments are for tests.
int cgroup_cpu_quota(const std::string & cgroup_root       = "/sys/fs/cgroup",
                     const std::string & proc_self_cgroup  = "/proc/self/cgroup");

// The smaller of the CPUs this process is allowed to run on (its affinity) and its
// cgroup quota; at least 1.
int effective_cpu_count();

} // namespace vwedjat
