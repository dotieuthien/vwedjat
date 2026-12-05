# Agent guide

Instructions for coding agents (and a short checklist for humans). `README.md` is the
source of truth for the layout, the runtime ("How it works") and the recipes
("Development"); read the parts you touch rather than relying on this summary.

## Commands

```sh
cmake --preset cpu-debug                 # configure once; fetches ggml, json, httplib
cmake --build --preset cpu-debug
ctest --preset cpu-debug                 # CI runs the same with cpu-release on Linux, macOS, Windows
build/cpu-debug/bin/vwedjat inspect <model.gguf>   # detection, hparams, pipeline; reads no weights
```

- Configure hangs at `GGML_MACHINE_SUPPORTS_...`: add `-DGGML_NATIVE=OFF`.
- Offline: `-DVWEDJAT_GGML_SOURCE_DIR=<ggml checkout>`.
- Checkpoints go in `models/` (git-ignored). The real-checkpoint test loads every weight:

  ```sh
  VWEDJAT_TEST_NEMOTRON=$PWD/models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf ctest --preset cpu-debug
  ```

  Source: `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` in
  https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b. Other Nemotron GGUFs on
  Hugging Face use other schemas and do not load.

## Conventions

- Runtime concepts use sglang-omni's names (`Coordinator`, `Stage`, `ModelRunner`,
  `StagePayload`, `*Scheduler`). Stage names match the sglang-omni model.
- C++17; no warnings under `-Wall -Wextra -Wpedantic` (GCC, Clang), and it must also
  build with MSVC (CI covers Windows).
- Errors: `std::runtime_error` for bad input and checkpoints, `std::logic_error` for code
  not implemented yet. Messages name the file, the tensor or key, and both values.
- Unfinished code is `// TODO: <what is missing>`.
- Only `include/vwedjat/` is public (`<vwedjat/...>`); internal headers are included as
  `"core/..."`, `"pipeline/..."`, `"models/..."`.
- The engine takes and returns mono float PCM. WAV and HTTP stay in `src/serve/`.
- Every change keeps `ctest` green and adds tests next to the feature
  (`tests/test_<area>.cpp`). Tests that need a real checkpoint are skipped unless a
  `VWEDJAT_TEST_*` variable names it.
- A block shared by two models moves to `src/layers/`.

## Models and weights

- A model lives in `src/models/<name>/`; the README's "Add a model" has the steps.
- hparams are `Key{"gguf.key", "config.json.path"}` constants in `<name>.cpp`. For a format
  we define (CosyVoice3), those keys and the tensor names are the contract the converter
  must write.
- Weights: the model declares every tensor with `WeightLoader::require` / `optional` and
  the shape its hparams imply, in ggml order (innermost first: PyTorch `[out, in]` is
  `{in, out}`). `load()` refuses missing, mis-shaped, truncated and unused tensors; do not
  weaken these checks to make a file load. Use `ignore_prefix` only for tensors the model
  really never needs.
- Refuse checkpoint variants the code does not implement (see `check_supported` in
  `nemotron_asr.cpp`) instead of loading them and computing garbage.

## Porting

- Rewrite networks as plain ggml graph code; do not vendor another project's runtime.
- Keep the original SPDX / license header on every ported file.
- Nemotron ASR comes from NeMo-Speech.cpp (Apache-2.0). Port the stock-ggml path only,
  never `NEMO_SPEECH_CUDA_FAST_PATHS`. The README maps our files to theirs.
- Port one module at a time and compare it with the reference on the same GGUF and input.

## Verification

Before saying a change is done:

1. `cmake --build --preset cpu-debug` has no warnings and `ctest --preset cpu-debug` passes.
2. New behavior has a test that fails without the change.
3. Network code: final tokens match NeMo-Speech.cpp exactly on the same GGUF and audio;
   intermediate tensors are within a stated tolerance. Record the reference commit, the
   checkpoint, the input and the commands.
4. Say what you did not run (other presets, GPUs, Windows, the real-checkpoint test).
   Do not claim parity or a speedup you have not measured.

## Working in this repo

- Ask before `git commit`, `git push`, opening a PR or posting anything.
- One logical change per PR. Commit subjects are short and imperative
  ("Load weights onto a ggml device"); the body lists what changed.
  AI-assisted commits end with a `Co-Authored-By:` line naming the model.
- Comments explain why, not what; no references to the conversation, the task or a
  previous version of the code.
- Keep scratch scripts, dumps and notes out of the diff.
- Before a PR, run the self-review skill (`.claude/skills/self-review`).

## Pitfalls

Causes of wrong results found so far. Add one whenever you find another.

- **Nemotron `conv.batch_norm.*` is a LayerNorm** (`asr.encoder.conv_norm = layer_norm`):
  weight and bias only, no running statistics.
- **Planar Q8.** NeMo-Speech.cpp can store encoder Q8_0 tensors in a planar layout for its
  CUDA kernels: same type tag, different bytes. Only `asr.encoder.q8_layout = block_q8_0`
  works with stock ggml.
- **Mel hop length** comes from `asr.preprocessor.window_stride` (seconds), not a constant.
- **`asr.rnnt.prompt_dictionary`** holds `"lang:id"` aliases (`en-US:0`, `en:0`,
  `auto:101`), 121 entries for 128 prompt ids; it is not one language per id.
- **`preprocessor.fb`** is only written when the converter had librosa; NVIDIA's file has it.
- **Safetensors shapes** are outermost-first; `ModelFile` reverses them to ggml order. The
  bytes need no change.
