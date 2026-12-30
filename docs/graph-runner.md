# Graph runner

[GraphRunner](../src/core/graph.hpp) manages ggml graph allocation for a
selected device. A runner may keep several shapes resident. Each key has
its own allocation and generation. Long-lived model weights and per-request
history must outlive graphs that refer to them.

## Graph lifetime

1. Choose a key representing a compatible graph structure and shape. Call
   `begin(key, max_nodes)` to create a metadata context.
2. Create inputs, operations and outputs. Build the graph with `graph(output)`.
   Include all required side effects such as cache writes in the graph.
3. Call `alloc`, set input values, call `compute` and read the required results.
4. For a compatible graph with unchanged `generation(key)`, update the inputs
   and compute again. A different set of request IDs must supply fresh slot
   indices, lengths and masks.
5. A new `begin` or `release` for the same key invalidates prior references.
   Other keys retain their own allocations.

## Shape and memory trade-off

A bucketed batch can reuse one graph for nearby sizes. Padded rows need
isolated writes and must never appear in output. More keys reduce rebuilds
but retain more memory. Inspect `bytes()` alongside the separate weight and
state budgets. A graph cache hit and a KV cache hit describe different reuse.

[Implementation](../src/core/graph.cpp) · [Graph tests](../tests/test_graph.cpp)
