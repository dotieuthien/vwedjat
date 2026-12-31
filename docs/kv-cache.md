# KV cache

A Transformer that runs in steps attends to keys and values it computed in earlier steps.
`KVCachePool` ([`src/core/kv_cache.hpp`](../src/core/kv_cache.hpp)) keeps them: fixed memory on
the execution device, one place per scheduler slot, addressed by rows inside the model's graphs.

It is a building block of a model runner, next to `GraphRunner`. A model that has no attention
history across steps (Zipformer offline) does not construct one and pays nothing. A model that has
one uses the pool instead of its own tensors.

## Who owns what

| Owner | Responsibility |
| --- | --- |
| Scheduler | Which request has which slot, for how long. The only slot allocator. |
| ModelRunner, or its network object | The pool. Resets a slot when `SlotRequests::is_new()` says that it has a new request. |
| `KVCachePool` | Device memory, each slot's length and next position, the rows a graph reads and writes, bounds. |
| Model | Projections, attention, masks, RoPE or relative positions, what a chunk is, and any other state: convolution caches, LSTM state, sampled tokens. |
| `GraphRunner` | The graph's own memory. A graph can be rebuilt or released; the pool's tensors stay. |

The memory is allocated in the constructor, when the stage's runner is built, and freed with the
pool. Nothing is allocated on the device per request, chunk or token.

## Life of a slot

```text
scheduler gives slot 7 to a new request
        |
        v
reset(7)            zeros the slot, every length = 0
        |
        v
+-> set_rows(...)   fills the graph's row inputs from the lengths; checks slots and bounds
|       |
|   compute         the graph reads and writes the cache on the device
|       |
|   commit(7, n)    the step succeeded: length += n, once per step, not per layer
|       |
+-------+
        |
        v
request ends, is cancelled or fails: nothing to do; the next owner resets the slot
```

- A step that throws is not committed. The lengths are those before it, and what it left on the
  device is past the length (Append) or in the block that the next write goes over (SlidingWindow).
- Reset zeros the memory as well as the lengths. A mask that adds a large negative number does not
  hide a NaN, and a previous request can leave one.
- A slot's place in the batch can change from step to step. Only the slot number addresses it.

## Groups and histories

A pool has one or more groups: attention caches with their own number of layers, K/V heads, head
dimension, capacity, type, layouts and history. Lengths are kept per group and slot.

| `KVHistory` | A write goes to | `commit(n)` takes | Refused | For |
| --- | --- | --- | --- | --- |
| `Append` | The position after the last one | Whole blocks | Past the capacity | Self-attention of a decoder |
| `Static` | Position 0, once per request | Any length up to the capacity | A second write before `reset()` | Cross-attention to a source |
| `SlidingWindow` | The next block of a ring, over the oldest when full | Whole blocks | A part of a block | Streaming with a limited left context |

Append never drops old positions: a model that generates must stop at the capacity.

`block` is how many positions a write stores side by side: 1 for tokens, a chunk for a ring, the
capacity for a source that is written whole. Larger blocks take fewer rows. A part of a block is refused
where more can follow, as the next write could not start there: a sequence whose steps have any length
uses a block of 1.

## Memory layout

Each layer has a K and a V tensor, with the slot outermost, so that a slot is one contiguous row:

| `KVLayout` | Tensor, innermost first | Read as it lies by |
| --- | --- | --- |
| `DimFirst` | `[head_dim, capacity, n_heads, slots]` | `ggml_mul_mat(k, q)` |
| `PositionFirst` | `[capacity, head_dim, n_heads, slots]` | `ggml_mul_mat(v, attn)` |

The model picks a layout for K and one for V. `PositionFirst` saves the attention a transpose of V.
With a block of 1 it writes a row per element, so a V that grows token by token can be cheaper as
`DimFirst` with the transpose in the graph.

The type is F32, or F16 or BF16 where the device has the operations; the constructor checks. Graphs
read and write F32 in every case.

### Memory accounting

```text
slot_bytes() = sum over groups of 2 * n_layers * n_heads * head_dim * capacity * bytes per element
bytes()      = slot_bytes() * (max_slots + padding_slots) + the device's alignment
```

`bytes()` is the allocated size. It covers the pool only: weights, graphs and the model's other
state come on top. All of it is held from the start, whatever the load.

## In a graph

A graph addresses the cache by row numbers that are graph inputs, shared by all layers. The graph
therefore depends on the shape of the batch only, and `GraphRunner` can keep it for other slots,
orders and lengths.

```cpp
// once per shape
KVReadRows  past = pool.read_rows(ctx, group, n_batch, n_read);
KVWriteRows next = pool.write_rows(ctx, group, n_batch, n_write);
for (int l = 0; l < n_layers; ++l) {
    // k, v: this step's projections, F32
    KVPair now = pool.write(ctx, next, l, {k, v});
    KVPair all = pool.read(ctx, past, now);    // [head_dim, n_read, n_heads, n_batch] if DimFirst
    // ... attention over all.k and all.v
}

// every step
pool.set_rows(past, slots);
pool.set_rows(next, slots);
gr.compute(gf);
for (int slot : slots) pool.commit(group, slot, n);
```

- **Write first, then read.** Reading `write()`'s result gives the history with this step in it, and
  the graph has the dependency. Reading the old cache and concatenating the new keys costs more
  than it looks: ggml's CUDA concat along an inner dimension launches a kernel per batch item. If a model
  needs the cache as it was before the step, it reads `pool.state(group, layer)` and expands the
  writes into the graph after everything that reads.
- **A read copies.** The slots of a batch are in no order, so `read()` gathers them with
  `ggml_get_rows`. A view would do only for a batch that is one run of slots, and its offset would be
  part of the graph.
- **Order of the elements written.** `[head_dim, block, n_heads, n_positions / block, n_batch]`, or
  with `head_dim` and `block` exchanged for `PositionFirst`. With a block of 1 this is a projection
  reshaped to heads, without a permute.
- **Part of the history.** `n_read` below the capacity reads positions `0 .. n_read - 1` of each
  slot. It is part of the graph's shape: round it up to a few sizes and give each its own key.
- **Padded batches.** A pool with padding slots takes fewer slots than the graph has items. The items
  past them read the first padding slot, whose content means nothing. Each writes blocks of its own,
  because `ggml_set_rows` is undefined where two writes meet: the padding slots need room for a write of
  every padding item, and a batch that has more is refused.
- **Masks.** Items have different lengths: mask what is past `length(group, slot)`. In a ring,
  `next(group, slot)` is where the next block goes, over the oldest of a full ring: what the mask
  and the positions start from.

## Add a pool to a model

1. Derive `<Model><Stage>KVCachePool` in the model's folder. It names the groups and builds their
   configurations from the hparams. The base has no virtual functions: a subclass adds what its
   model needs under the model's words.
2. Let the runner or its network object own it, with `stage.params.max_slots`.
3. Call `reset(slot)` for a new request, before anything reads its lengths.
4. Take the lengths from the pool, not from a second counter in the runner.
5. Test a batch against each request alone, a reused slot, and the last position.

### A streaming encoder: Nemotron

`NemotronEncoderKVCachePool` has one group: `SlidingWindow`, all layers, `left_context + chunk_enc()`
positions in blocks of `chunk_enc()`, F32, K `DimFirst` and V `PositionFirst`. A padding slot has room for a ring of chunks: one is
enough up to batches of 64 with the published checkpoint, and batches of 128 take three.

```text
Two blocks of left context, one letter per chunk

incoming   ring before   ring read and attended to   next
A          [ - - - ]     [ A - - ]                   1
B          [ A - - ]     [ A B - ]                   2
C          [ A B - ]     [ A B C ]                   0
D          [ A B C ]     [ D B C ]                   1
E          [ D B C ]     [ D E C ]                   2
```

The ring has room for the left context and the chunk, so the block that a chunk goes over is the one
that its frames no longer see. The graph writes the chunk, then reads the ring: a full ring is exactly
what the chunk attends to, and the mask hides only the blocks not filled yet. The keys stay in ring
order. The encoder computes the position scores oldest key first and picks them in ring order, from
`next()`. The convolution caches stay in the encoder, which gives the padding items rows of their own
there too: they are not K/V.

### A history that only grows, and one kept twice: VoiceChat

`VoiceChatThinkerKVCachePool` has one group for the 4 attention blocks among the LLM's 56: `Append`,
8 K/V heads, a position a frame up to the longest conversation, K `DimFirst` and V `PositionFirst`.
A call writes its positions, then reads the first 64, 128, ... positions of its conversations, the
next size that holds the longest one: a graph per size, and the mask hides what a conversation does
not have yet. A prefill writes several positions of one slot and commits them together. The
Mamba-2 states stay in the LLM: they are not K/V. A pattern without attention has no pool, and
counts its positions itself.

`VoiceChatTalkerKVCachePool` is the speech generator's: one `Append` group over its 28 blocks, 16
heads, the voice prompt's 37 positions and then a position a frame, with 2 * `max_slots` slots.
The guidance computes every frame twice, with its text and without, so a conversation has two of
the pool's slots (`row(slot, 0)`, `row(slot, 1)`), written and committed together. Every
conversation starts behind the voice prompt: the prompt's frames are computed once, in slot 0,
their keys and values read back into tensors of the speech generator's on the device, and a new
request is `reset()` of both slots, one graph that writes the prompt's positions into them from
there, and `commit()` of those. The frames follow.

Both pools take their type from the checkpoint (`Params::kv_cache_type`): F32, or BF16 for a
folder converted with it, which halves a slot's 3234 MiB and moves the speech generator's
audio codes away from the reference's.

### An encoder-decoder

A decoder with grouped K/V heads over text, and one K/V head per query head over the source.
`DecoderPool` in [`tests/test_kv_cache.cpp`](../tests/test_kv_cache.cpp) is a small one that runs.

```cpp
class MyDecoderKVCachePool : public KVCachePool {
public:
    enum Group { kSelf, kCross };
    MyDecoderKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots)
        : KVCachePool("my-model decoder", device, max_slots, /*padding_slots =*/ 0, groups(p)) {}

private:
    static std::vector<KVGroupConfig> groups(const Params & p) {
        KVGroupConfig self, cross;
        self.name     = "self-attention";
        self.history  = KVHistory::Append;
        self.n_layers = p.n_layers;
        self.n_heads  = p.n_kv_heads;
        self.head_dim = p.head_dim;
        self.capacity = p.max_length;       // prompt included
        cross          = self;
        cross.name     = "cross-attention";
        cross.history  = KVHistory::Static;
        cross.n_heads  = p.n_heads;
        cross.capacity = p.max_source_frames;
        cross.block    = cross.capacity;    // written whole, zeros past the source's end
        cross.v_layout = KVLayout::PositionFirst;
        return {self, cross};
    }
};
```

A new request: `reset(slot)`, one graph that writes `kCross`, `commit(kCross, slot, n_frames)` with the
real number of frames. Then every step writes and commits `kSelf` and only reads `kCross`. A sampled
token enters `kSelf` in the step that consumes it, not in the one that predicts it.

## What it refuses

A `std::logic_error` names the pool, the group, the slot and both values, before the step runs: a slot
outside the pool or twice in a batch, more slots than the graph has items (or fewer, without a padding
slot), a write past the capacity, a second write of a `Static` group, a part of a ring's block, a tensor
of the wrong size, and an impossible configuration. Too little device memory or a type that the device
cannot read and write in place is a `std::runtime_error`.

## Limits

- Memory is reserved for the longest request in every slot. There are no pages, no sharing of
  prefixes between requests and no offloading to the host.
- One thread uses a pool: the stage's.
