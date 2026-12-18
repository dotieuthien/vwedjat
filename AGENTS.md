# Agent guide

Instructions for coding agents (and a short checklist for humans). `docs/development.md`
is the source of truth for the layout, the runtime ("How it works") and the recipes
("Add a model", "Add a batch policy"); read the parts you touch rather than relying on this
summary. `README.md` is for users: keep it to what they need to build and run.

## Commands

```sh
cmake --preset cpu-debug                 # configure once; fetches ggml, json, httplib
cmake --build --preset cpu-debug
ctest --preset cpu-debug                 # CI runs the same with cpu-release on Linux, macOS, Windows
build/cpu-debug/bin/vwedjat inspect --model <model.gguf>   # detection, hparams, pipeline; reads no weights
```

- One test: `ctest --preset cpu-debug -R test_scheduler`. Each `tests/test_<area>.cpp` is
  one executable (in `build/<preset>/bin`) with its own `CHECK` macro and `main()`, no test
  framework; `tests/CMakeLists.txt` registers it, linking `vwedjat_serve` if it needs WAV
  or HTTP.
- Benchmark client tests (Python): `pip install -r benchmarks/requirements.txt`, then
  `python -m unittest benchmarks.test_benchmarks` from the repo root.
- Configure hangs at `GGML_MACHINE_SUPPORTS_...`: add `-DGGML_NATIVE=OFF`.
- Offline: `-DVWEDJAT_GGML_SOURCE_DIR=<ggml checkout>`.
- Checkpoints go in `models/` (git-ignored), or are downloaded by `--model user/name` to
  the Hugging Face cache (`~/.cache/huggingface/hub`). The real-checkpoint tests load every
  weight of both formats and compare them:

  ```sh
  vwedjat inspect --model nvidia/nemotron-3.5-asr-streaming-0.6b --load-format gguf          # downloads
  vwedjat inspect --model nvidia/nemotron-3.5-asr-streaming-0.6b --load-format safetensors
  D=$(echo ~/.cache/huggingface/hub/models--nvidia--nemotron-3.5-asr-streaming-0.6b/snapshots/*)
  VWEDJAT_TEST_NEMOTRON=$D/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf \
  VWEDJAT_TEST_NEMOTRON_SAFETENSORS=$D VWEDJAT_TEST_NEMOTRON_WAV=speech.wav ctest --preset cpu-debug
  ```

  Other Nemotron GGUFs on Hugging Face use other schemas and do not load.
  `VWEDJAT_TEST_NEMOTRON_TEXT=<transcript>` also checks the text exactly. Offline Zipformer:
  `VWEDJAT_TEST_ZIPFORMER_OFFLINE=<folder with config.json and model.safetensors>` and
  `VWEDJAT_TEST_ZIPFORMER_WAVS=<a.wav,b.wav,...>` (16 kHz mono, different lengths).
  `VWEDJAT_TEST_DEVICE=CPU` picks the device (default: the first GPU, else the CPU).
  Moshi: `VWEDJAT_TEST_MOSHI=<GGUF from tools/convert/moshi_to_gguf.py>` and
  `VWEDJAT_TEST_MOSHI_REF=<folder of moshi-ggml outputs>`; `tests/test_moshi.cpp` lists the files.

## Conventions

- Runtime concepts use sglang-omni's names (`Coordinator`, `Stage`, `ModelRunner`,
  `StagePayload`, `Scheduler`, `BatchPolicy`). Stage names match the sglang-omni model.
- C++17; no warnings under `-Wall -Wextra -Wpedantic` (GCC, Clang), and it must also
  build with MSVC (CI covers Windows).
- Errors: `std::runtime_error` for bad input and checkpoints, `std::logic_error` for code
  not implemented yet. Messages name the file, the tensor or key, and both values.
- Unfinished code is `// TODO: <what is missing>`.
- Measure with the framework, not ad hoc timers: time model steps with `metrics::Span`
  (`<vwedjat/metrics.hpp>`), and report numbers from `vwedjat bench`. New runtime metrics
  are `vwedjat_<name>` with a `model` label (Prometheus names have no `:`).
- Only `include/vwedjat/` is public (`<vwedjat/...>`); internal headers are included as
  `"core/..."`, `"pipeline/..."`, `"models/..."`.
- The engine takes and returns mono float PCM. WAV and HTTP stay in `src/serve/`.
- Every change keeps `ctest` green and adds tests next to the feature
  (`tests/test_<area>.cpp`). Tests that need a real checkpoint are skipped unless a
  `VWEDJAT_TEST_*` variable names it.
- A block shared by two models moves to `src/layers/`.

## Models and weights

- A model lives in `src/models/<name>/`; `docs/development.md` "Add a model" has the steps.
- hparams are `Key{"gguf.key", "config.json.path"}` constants in `<name>.cpp`. For a format
  we define (CosyVoice3), those keys and the tensor names are the contract the converter
  must write.
- Weights: the model declares every tensor with `ModelLoader::require` / `optional` and
  the shape its hparams imply, in ggml order (innermost first: PyTorch `[out, in]` is
  `{in, out}`). `load()` refuses missing, mis-shaped, truncated and unused tensors; do not
  weaken these checks to make a file load. Use `ignore_prefix` only for tensors the model
  really never needs.
- Refuse checkpoint variants the code does not implement (see `check_supported` in
  `nemotron_3_5_asr_streaming.cpp`) instead of loading them and computing garbage.

## Porting

- Rewrite networks as plain ggml graph code; do not vendor another project's runtime.
- Keep the original SPDX / license header on every ported file, and add "Modified for
  vwedjat." under it (Apache-2.0 asks modified files to say so).
- Port the stock-ggml path of a reference only; leave out vendor-specific fast paths.
- Port one module at a time and compare it with the reference on the same GGUF and input.
- Name the reference in the PR, not in the code or the README.

## Verification

Before saying a change is done:

1. `cmake --build --preset cpu-debug` has no warnings and `ctest --preset cpu-debug` passes.
2. New behavior has a test that fails without the change.
3. Network code: final tokens match the reference implementation exactly on the same GGUF and audio;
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
- **Planar Q8.** A converter can store encoder Q8_0 tensors in a planar layout for custom
  CUDA kernels: same type tag, different bytes. Only `asr.encoder.q8_layout = block_q8_0`
  works with stock ggml.
- **Mel hop length** comes from `asr.preprocessor.window_stride` (seconds), not a constant.
- **`asr.rnnt.prompt_dictionary`** holds `"lang:id"` aliases (`en-US:0`, `en:0`,
  `auto:101`), 121 entries for 128 prompt ids; it is not one language per id.
- **`preprocessor.fb`** is only written when the converter had librosa; NVIDIA's file has it.
- **Safetensors shapes** are outermost-first; `SafetensorsLoader` reverses them to ggml order. The
  bytes need no change.
- **Signed download URLs.** Hugging Face redirects files to a CDN URL whose query is signed.
  cpp-httplib before 0.70 re-sorts the query (HTTP 403 "invalid resource"), and its own
  redirect handling re-encodes the URL: `model_source.cpp` follows redirects itself.
- **Fetched headers keep their archive time** with `DOWNLOAD_EXTRACT_TIMESTAMP TRUE`: after a
  version bump, objects built against the old header are not rebuilt and mix two ABIs
  (a crash in httplib). Keep it `FALSE`.
- **Moshi feeds back its raw output.** The LM's next input is the frame it generated,
  G[t]; the aligned frame (text and codebook 0 of G[t-1], codebooks 1.. of G[t]) only goes
  to the decoder. Feeding the aligned frame back shifts the codebooks against each other.
  The LM's first step reads initial tokens only and outputs nothing.
- **Mimi's downsampling conv pads its first frame by repeating the first sample**; the
  SEANet convs pad with zeros.
- **Mimi's attention ring at wraparound.** Mimi stores both keys of a 25 Hz pair before
  either query; once the 250-position ring wraps, the first query masks the slot the
  second key overwrites.
- **`CPPHTTPLIB_OPENSSL_SUPPORT` changes httplib's classes.** Every file that includes
  `httplib.h` must see the same value, so it is set on the `httplib` target
  (`cmake/httplib.cmake`), never on one library or test.
