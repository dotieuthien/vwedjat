#pragma once

// Runs ggml graphs on one device, with the CPU as fallback for the ops that
// device does not support. One per thread: the stage thread that owns a runner.
//
//     GraphRunner gr(weights.device());
//     ggml_context * ctx = gr.begin();          // metadata only, valid until the next begin()
//     ggml_tensor  * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
//     ggml_set_input(x);
//     ggml_tensor  * y   = ...;                 // ops on x and on weight tensors
//     ggml_set_output(y);
//     ggml_cgraph  * gf  = gr.graph(y);
//     gr.alloc(gf);                             // inputs get memory here
//     ggml_backend_tensor_set(x, data, 0, ggml_nbytes(x));
//     gr.compute(gf);
//     ggml_backend_tensor_get(y, out, 0, ggml_nbytes(y));
//
// Tensors that already have a buffer (weights, persistent state) are used in place.
//
// A caller that runs a few graph shapes again and again gives each a key. Keys are the
// runner's, not a caller's: two callers on one runner must not use the same key, so a
// caller that keys its graphs gets a runner of its own.
//   - a key's graph is built in the key's own memory, at the same addresses every time. A
//     backend that records graphs (CUDA graphs) identifies a graph by its address and
//     replays it only while its shapes are the same, so shapes must not share memory.
//   - a key's graph stays allocated until the next begin() or release() of that key,
//     whatever other keys do: while generation(key) is unchanged, set its inputs and
//     compute() it again, without building it. That memory adds up over the keys:
//     bytes() says how much a key holds, release() gives it back.

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <map>
#include <vector>

namespace vwedjat {

class GraphRunner {
public:
    static constexpr size_t kMaxNodes = 16384;

    // n_threads <= 0: every CPU this process may use (effective_cpu_count()), for the CPU backends
    explicit GraphRunner(ggml_backend_dev_t device, int n_threads = 0);
    ~GraphRunner();
    GraphRunner(const GraphRunner &) = delete;
    GraphRunner & operator=(const GraphRunner &) = delete;

    ggml_backend_dev_t device() const { return device_; }

    // Frees the previous graph of `key`: it cannot be computed after this.
    // max_nodes: at least the tensors the graph creates; it sizes the key's memory.
    ggml_context * begin(uint64_t key = 0, size_t max_nodes = kMaxNodes);
    uint64_t       generation(uint64_t key) const; // changes at every begin(key) and release(key)
    size_t         bytes(uint64_t key) const;      // memory the key's allocated graph holds, on every backend
    void           release(uint64_t key);          // frees the key's graph and that memory
    ggml_cgraph *  graph(ggml_tensor * out);     // graph of `out` (expand more with ggml_build_forward_expand)
    void           alloc(ggml_cgraph * gf);      // throws std::runtime_error
    void           compute(ggml_cgraph * gf);    // throws std::runtime_error

private:
    ggml_backend_dev_t          device_  = nullptr;
    std::vector<ggml_backend_t> backends_;       // device first, then the CPU unless the device is the CPU
    struct Meta {                                // tensor and graph metadata of a key's graph
        std::vector<uint8_t> buf;
        ggml_context *       ctx        = nullptr;
        size_t               max_nodes  = 0;
        ggml_backend_sched_t sched      = nullptr; // the key's own allocation: other keys' graphs stay allocated
        ggml_cgraph *        gf         = nullptr;
        uint64_t             generation = 0;
    };
    std::map<uint64_t, Meta>    metas_;
    Meta *                      current_    = nullptr;
    Meta &                      meta_of(ggml_cgraph * gf);
};

} // namespace vwedjat
