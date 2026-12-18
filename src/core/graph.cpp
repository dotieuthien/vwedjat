#include "core/graph.hpp"

#include "core/cpu.hpp"

#include <stdexcept>
#include <string>

namespace vwedjat {

namespace {

void set_threads(ggml_backend_t backend, int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) return;
    auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn) fn(backend, n_threads);
}

} // namespace

GraphRunner::GraphRunner(ggml_backend_dev_t device, int n_threads) : device_(device) {
    if (n_threads <= 0) n_threads = effective_cpu_count();
    ggml_backend_t main = ggml_backend_dev_init(device, nullptr);
    if (!main) {
        throw std::runtime_error(std::string("cannot initialize device ") + ggml_backend_dev_name(device));
    }
    backends_.push_back(main);
    if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!cpu) {
            ggml_backend_free(main);
            throw std::runtime_error("cannot initialize the CPU backend");
        }
        backends_.push_back(cpu);
    }
    for (ggml_backend_t b : backends_) set_threads(b, n_threads);
}

GraphRunner::~GraphRunner() {
    for (auto & [key, meta] : metas_) {
        if (meta.ctx) ggml_free(meta.ctx);
        if (meta.sched) ggml_backend_sched_free(meta.sched);
    }
    for (ggml_backend_t b : backends_) ggml_backend_free(b);
}

ggml_context * GraphRunner::begin(uint64_t key, size_t max_nodes) {
    Meta & meta = metas_[key];
    if (meta.ctx) ggml_free(meta.ctx);
    if (meta.max_nodes != max_nodes) {
        meta.max_nodes = max_nodes;
        meta.buf.resize(ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false));
    }
    ggml_init_params params = {meta.buf.size(), meta.buf.data(), /*no_alloc =*/ true};
    meta.ctx = ggml_init(params);
    current_ = &meta;
    ++meta.generation;
    meta.gf = nullptr;
    if (!meta.sched) {
        meta.sched = ggml_backend_sched_new(backends_.data(), nullptr, int(backends_.size()), kMaxNodes,
                                            /*parallel =*/ false, /*op_offload =*/ true);
    } else {
        ggml_backend_sched_reset(meta.sched);
    }
    return meta.ctx;
}

uint64_t GraphRunner::generation(uint64_t key) const {
    const auto it = metas_.find(key);
    return it == metas_.end() ? 0 : it->second.generation;
}

size_t GraphRunner::bytes(uint64_t key) const {
    const auto it = metas_.find(key);
    if (it == metas_.end() || !it->second.sched) return 0;
    size_t n = 0;
    for (ggml_backend_t b : backends_) n += ggml_backend_sched_get_buffer_size(it->second.sched, b);
    return n;
}

void GraphRunner::release(uint64_t key) {
    const auto it = metas_.find(key);
    if (it == metas_.end()) return;
    Meta & meta = it->second; // its metadata buffer stays: the key keeps its addresses
    if (meta.ctx) ggml_free(meta.ctx);
    if (meta.sched) ggml_backend_sched_free(meta.sched);
    meta.ctx   = nullptr;
    meta.sched = nullptr;
    meta.gf    = nullptr;
    ++meta.generation;
    if (current_ == &meta) current_ = nullptr;
}

GraphRunner::Meta & GraphRunner::meta_of(ggml_cgraph * gf) {
    if (current_ && current_->gf == gf) return *current_;
    for (auto & [key, meta] : metas_) {
        if (meta.gf == gf) return meta;
    }
    throw std::logic_error("GraphRunner: a graph that is not the last one of its key");
}

ggml_cgraph * GraphRunner::graph(ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph_custom(current_->ctx, current_->max_nodes, false);
    ggml_build_forward_expand(gf, out);
    current_->gf = gf;
    return gf;
}

void GraphRunner::alloc(ggml_cgraph * gf) {
    if (!ggml_backend_sched_alloc_graph(meta_of(gf).sched, gf)) {
        throw std::runtime_error(std::string("cannot allocate a graph on ") + ggml_backend_dev_name(device_));
    }
}

void GraphRunner::compute(ggml_cgraph * gf) {
    if (ggml_backend_sched_graph_compute(meta_of(gf).sched, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("graph compute failed on ") + ggml_backend_dev_name(device_));
    }
}

} // namespace vwedjat
