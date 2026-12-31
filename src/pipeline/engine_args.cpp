// Engine args of a task (--asr.engine.*, --tts.engine.*, --s2s.engine.*), applied to every stage of a
// model's pipeline before its schedulers and model runners are built: both size their
// states from StageConfig::params.

#include <vwedjat/pipeline.hpp>

#include <climits>
#include <stdexcept>

namespace vwedjat {

namespace {

template <typename Args>
auto & task_args(Args & args, Task task) {
    switch (task) {
    case Task::ASR: return args.asr;
    case Task::TTS: return args.tts;
    case Task::S2S: return args.s2s;
    }
    throw std::invalid_argument("unknown engine task");
}

constexpr Task kTasks[] = {Task::ASR, Task::TTS, Task::S2S};

const char * const kUsage = "per-task engine flags are --<task>.engine.<key> N, with task asr, tts or s2s and key "
                            "max_slots or max_batch_size";

std::optional<int> & field(EngineArgs & args, const std::string & key, const std::string & flag) {
    if (key == "max_slots") return args.max_slots;
    if (key == "max_batch_size") return args.max_batch_size;
    throw std::invalid_argument(flag + ": unknown key '" + key + "' (keys: max_slots, max_batch_size)");
}

int positive(const std::string & flag, const std::string & value) {
    size_t    end = 0;
    long long v   = 0;
    try {
        v = std::stoll(value, &end);
    } catch (const std::exception &) {
        end = 0;
    }
    if (end == 0 || end != value.size() || v < 1 || v > INT_MAX) {
        throw std::invalid_argument(flag + " takes a positive integer, got '" + value + "'");
    }
    return int(v);
}

void check_positive(const char * key, const std::optional<int> & v) {
    if (v && *v < 1) {
        throw std::invalid_argument(std::string("engine arg ") + key + " must be at least 1, got " +
                                    std::to_string(*v));
    }
}

} // namespace

EngineArgs & TaskEngineArgs::of(Task task) { return task_args(*this, task); }
const EngineArgs & TaskEngineArgs::of(Task task) const { return task_args(*this, task); }

bool is_engine_flag(const std::string & flag) {
    return flag.size() > 2 && flag.compare(0, 2, "--") == 0 && flag.find('.') != std::string::npos;
}

void set_engine_arg(TaskEngineArgs & args, const std::string & flag, const std::string & value) {
    const std::string name = flag.substr(flag.compare(0, 2, "--") == 0 ? 2 : 0);
    const size_t      a = name.find('.'), b = a == std::string::npos ? a : name.find('.', a + 1);
    if (b == std::string::npos || name.compare(a + 1, b - a - 1, "engine") != 0 ||
        name.find('.', b + 1) != std::string::npos) {
        throw std::invalid_argument("unknown option " + flag + "; " + kUsage);
    }
    const std::string task = name.substr(0, a), key = name.substr(b + 1);
    EngineArgs *      of   = nullptr;
    for (Task t : kTasks) {
        if (task == to_string(t)) of = &args.of(t);
    }
    if (!of) throw std::invalid_argument(flag + ": unknown task '" + task + "' (tasks: asr, tts, s2s)");
    field(*of, key, flag) = positive(flag, value);
}

void check_engine_args(const TaskEngineArgs & args, const std::vector<Task> & tasks) {
    for (Task t : kTasks) {
        bool loaded = false;
        for (Task u : tasks) loaded |= u == t;
        if (!args.of(t).empty() && !loaded) {
            throw std::invalid_argument(std::string("--") + to_string(t) + ".engine.* is set, but no " + to_string(t) +
                                        " model is loaded");
        }
    }
}

PipelineConfig resolve_pipeline_config(const Model & model, const TaskEngineArgs & args) {
    PipelineConfig     config = model.pipeline_config();
    const EngineArgs & e      = args.of(model.task());
    check_positive("max_slots", e.max_slots);
    check_positive("max_batch_size", e.max_batch_size);
    for (StageConfig & stage : config.stages) {
        if (e.max_slots) stage.params.max_slots = *e.max_slots;
        if (e.max_batch_size) stage.params.max_batch_size = *e.max_batch_size;
    }
    return config;
}

std::string describe_limits(const SchedulerParams & p) {
    return "max_slots " + std::to_string(p.max_slots) + ", max_batch_size " + std::to_string(p.max_batch_size) +
           ", max_batch_units " + std::to_string(p.max_batch_units);
}

} // namespace vwedjat
