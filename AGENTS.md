# Agent guide

Instructions for coding agents (and a short checklist for humans). `docs/development.md`
is the source of truth for the layout, the runtime ("How it works") and the recipes
("Add a model", "Customize a scheduler"); read the parts you touch rather than relying on this
summary. `README.md` is for users: keep it to what they need to build and run.

## Repository skills

- [vwedjat-codebase](.agents/skills/vwedjat-codebase/SKILL.md) covers how to implement, debug, test and document changes. Use it for coding tasks.
- [principal-architect](.agents/skills/principal-architect/SKILL.md) covers engineering principles, design decisions and read-only architecture reviews. Use it for proposals and reviews of scheduler policy, pipeline boundaries, shared runtime or resource trade-offs.
- For work spanning both, evaluate the design first, then follow the codebase guide for implementation. A review request alone stays read-only.

## Commands

```sh
cmake --preset cpu-debug                 # configure once; fetches ggml, json, httplib
cmake --build --preset cpu-debug
ctest --preset cpu-debug                 # CI runs the same with cpu-release on Linux, macOS, Windows
build/cpu-debug/bin/vwedjat inspect --model <model.gguf>   # detection, hparams, pipeline; reads no weights
```

- Configure hangs at `GGML_MACHINE_SUPPORTS_...`: add `-DGGML_NATIVE=OFF`.
- Offline: `-DVWEDJAT_GGML_SOURCE_DIR=<ggml checkout>`.
- CUDA builds replay recorded graphs (CUDA graphs). `-DGGML_CUDA_GRAPHS=OFF` at configure or
  `GGML_CUDA_DISABLE_GRAPHS=1` at run time turns it off; `GGML_CUDA_GRAPH_DEBUG=1` logs what is recorded.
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

  The tests that run the model need a GPU (they take minutes on a CPU): they use the first
  GPU, or `VWEDJAT_TEST_NEMOTRON_DEVICE=<name from vwedjat devices>`, and are skipped without
  one. The weight comparison runs anywhere. Other Nemotron GGUFs on Hugging Face use other
  schemas and do not load.

## Conventions

- Runtime concepts use sglang-omni's names (`Coordinator`, `Stage`, `ModelRunner`,
  `StagePayload`, `Scheduler`, `SimpleScheduler`, `SessionScheduler`, ...). Stage names
  match the sglang-omni model, unless a model is split into more stages than there
  (Nemotron: `features`, `encoder`, `decoder`).
- Every stage of a model runs a scheduler of the model's own, derived from the stage's
  core scheduler and named `<Model><Stage><Core>` (`NemotronAsrSessionScheduler`,
  `name()` `nemotron_asr_session_scheduler`), even when it overrides nothing yet;
  `stage_scheduler()` refuses a missing, mis-derived or misnamed one. A model's other
  classes take the same prefix (`NemotronAsrModelRunner`).
- A model declares the endpoints it serves (`Model::capabilities()`); the server does not
  infer them from the task or the schedulers.
- The shared runtime (`include/vwedjat/`, `src/core/`, `src/scheduling/`, `src/pipeline/`)
  does not change for one model. A model overrides scheduler hooks in its own folder; a
  change to the shared code is a PR of its own, reviewed by the code owners
  (`.github/CODEOWNERS`).
- C++17; no warnings under `-Wall -Wextra -Wpedantic` (GCC, Clang), and it must also
  build with MSVC (CI covers Windows).
- Errors: `std::runtime_error` for bad input and checkpoints, `NotImplemented`
  (`<vwedjat/model_runner.hpp>`, a `std::logic_error`) for code not written yet, and
  `std::logic_error` for a caller that breaks a contract. Messages name the file, the
  tensor or key, and both values. A request that fails on `NotImplemented` gets HTTP 501,
  on anything else 500; the server keeps the message in its log, not in the answer.
- Unfinished code is `// TODO: <what is missing>`.
- Measure with the framework, not ad hoc timers: time model steps with `metrics::Span`
  (`<vwedjat/metrics.hpp>`), and report numbers from `vwedjat bench`. New runtime metrics
  are `vwedjat_<name>` with a `model` label (Prometheus names have no `:`).
- Only `include/vwedjat/` is public (`<vwedjat/...>`); internal headers are included as
  `"core/..."`, `"pipeline/..."`, `"models/..."`.
- The engine takes and returns mono float PCM. WAV and HTTP stay in `src/serve/`.
- Every change keeps `ctest` green and adds tests next to the feature
  (`tests/test_<area>.cpp`). Tests that need a real checkpoint are skipped unless a
  `VWEDJAT_TEST_*` variable names it, and those that run the model are also skipped
  unless there is a GPU.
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
- Before a PR, review the diff against the codebase skill and the verification checklist above.

## Pitfalls

Causes of wrong results found so far. Add one whenever you find another.

- **Nemotron `conv.batch_norm.*` is a LayerNorm** (`asr.encoder.conv_norm = layer_norm`):
  weight and bias only, no running statistics.
- **Planar Q8.** A converter can store encoder Q8_0 tensors in a planar layout for custom
  CUDA kernels: same type tag, different bytes. Only `asr.encoder.q8_layout = block_q8_0`
  works with stock ggml.
- **The CPU and CUDA quantize activations for quantized weights.** ggml's `mul_mat` with a
  Q8 weight rounds the other operand to 8 bits per block of 32 (CPU, and CUDA's `mmq` /
  `mmvq` kernels), so a last-bit difference upstream (another build, another batch size)
  can move an encoder output, by a few percent or for one chunk by half, and change a
  borderline word. Float weights do not: compare tensors there.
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
- **`CPPHTTPLIB_OPENSSL_SUPPORT` changes httplib's classes.** Every file that includes
  `httplib.h` must see the same value, so it is set on the `httplib` target
  (`cmake/httplib.cmake`), never on one library or test.
- **CosyVoice3 stops on 200 token ids, masks one.** Every LLM output id from
  `speech_vocab_size` up (sos, eos, task_id, fill and 196 unused rows) ends generation, but
  before `min_len` the reference masks only `speech_vocab_size` itself: the other special ids
  can still end a request early.
- **CosyVoice3's special text tokens are not in its tokenizer files.** `<|endofprompt|>`,
  `[breath]`, the phoneme tokens and the rest are added at run time by `CosyVoice3Tokenizer`;
  `CosyVoice-BlankEN/` alone splits `<|endofprompt|>` into pieces, and every prompt needs it.
- **GGUF tensor names are at most 63 bytes.** A longer name writes but does not load
  (`gguf_init_from_reader: tensor name ... is too long`); converters must check it.
- **HiFT's waveform follows F0 to the last digit.** CosyVoice3's harmonic source adds F0 up
  into a phase of thousands of radians, so a 1e-5 change in the mel moves the PCM sample by
  sample while it sounds the same: compare HiFT's PCM given the reference's F0, and end to
  end by energy or spectrum. A streaming vocoder keeps the F0 of the frames it already gave
  (the reference recomputes it in double precision for the same reason).
- **Metal's matrix kernels round F32 to F16.** `kernel_mul_mm_f32_f32` tiles both operands
  in half precision: the CosyVoice3 flow's mel moves by ~0.6% on Metal, 5e-5 on the CPU.
  Compare network tensors with the reference on the CPU; give GPU tolerances their own numbers.
- **The CosyVoice3 DiT rotates only head 0.** x_transformers applies the rotary embedding to
  the first `head_dim` features of the unsplit projection, so the other heads see no position
  but the convolutional one.
- **CosyVoice3's last streaming chunk is not chunk-causal.** The reference's final flow call
  runs without `streaming` (full attention), the earlier ones with the chunk mask.
