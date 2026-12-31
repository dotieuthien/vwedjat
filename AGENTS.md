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
- CUDA builds patch the ggml they fetch (`cmake/patches/`), for Cohere only.
  `-DVWEDJAT_GGML_CUDA_PATCH=OFF` takes the patch back; a new ggml version needs a new patch.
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

  VoiceChat's checkpoint test loads every weight on the CPU (41 GiB of memory, half a minute
  once the file is cached); the folder also holds the base LLM's `tokenizer.json`:

  ```sh
  M=<folder of nvidia/NVIDIA-NemotronLabs-VoiceChat-11B>
  VWEDJAT_TEST_VOICECHAT=$M VWEDJAT_TEST_VOICECHAT_TOKENIZER=$M/tokenizer.json \
  ctest --preset cpu-release -R "voicechat|bpe_tokenizer"
  ```

  With the reference's dump cases it also compares every network, and a conversation end to
  end, with what the reference computed (`docs/development.md`, "Compare a network with its
  reference"). Run it on the CPU and on a GPU: the CPU is where a tensor is compared to
  float32 rounding, the GPU where TF32 and calls of several conversations show. It takes 12
  minutes on a CPU of 224 threads and a minute and a half on an H100.

  ```sh
  VWEDJAT_TEST_VOICECHAT=$M VWEDJAT_TEST_VOICECHAT_TOKENIZER=$M/tokenizer.json \
  VWEDJAT_TEST_VOICECHAT_DUMPS=<folder of the dump cases> VWEDJAT_TEST_VOICECHAT_DEVICE=CUDA0 \
  build/cuda-release/bin/test_nemotronlabs_voicechat build/cuda-release/tests
  ```

  `VWEDJAT_TEST_VOICECHAT_ONLY=<features|encoder|llm|transcript|tts|codec|chain|stages>` runs one
  network's comparisons (`stages`: the pipeline's); `VWEDJAT_TEST_VOICECHAT_WAV_OUT=<folder>` keeps what the agent says
  in the end to end cases.

  The same commands take the folder with the LLM's matrices in BF16 (23 GiB in place of 41),
  which this writes; the test has bounds of its own for it. `--parts all` also rounds the
  speech generator's backbone and asks for BF16 attention caches (half the memory of a slot):
  that folder gives the reference's text and not its audio codes, and the test has other
  rules for it (`docs/development.md`, "Compare a network with its reference").

  ```sh
  uv run tools/convert/voicechat_to_bf16.py --model $M --out <new folder> [--parts all]
  ```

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
- **CUDA multiplies float matrices as TF32.** ggml's CUDA backend sets cuBLAS to
  `CUBLAS_TF32_TENSOR_OP_MATH`, so an F32 `mul_mat` that goes through cuBLAS rounds its operands
  to 10 bits of mantissa: 3.4e-4 against the same product in doubles on an H100 (Nemotron's
  `joint.enc`). Two runs of one graph agree bit for bit; another graph shape, the CPU or a
  float32 reference do not, so compare tensors with a bound and tokens exactly. A stream alone
  hides most of it: VoiceChat's encoder, a frame a call, is 1.1e-4 from its reference, and the
  same stream in a call of two 1.7e-2 from itself alone (2.5e-6 and 1.1e-3 with cuBLAS forced to
  IEEE math). ggml's own kernels do the same from 4 columns on: an F32 matrix times up to 3
  columns is IEEE (`mmvf`), times 4 to 16 on TF32 tensor cores (`mmf`), so VoiceChat's LLM is
  3.3e-6 from its reference with one conversation in a call, and with 8 in a call 2.2e-3 from
  itself alone (no token changed).
- **`ggml_conv_2d` computes in half precision.** It makes F16 columns whatever the kernel's
  type, and the product rounds an F32 kernel with them: the subsampling of a float32
  FastConformer came out 1e-2 from its reference and the encoder's frames 5e-2 (VoiceChat, on
  the CPU; 3e-6 since). `fastconformer.cpp` builds F32 columns for an F32 kernel; F16 kernels
  (NVIDIA's Nemotron GGUF) stay on `ggml_conv_2d`.
- **A cache-aware encoder's streaming steps are not its whole-signal pass.** NeMo's
  `cache_aware_stream_step` and its `forward` over a whole recording pad the start of the
  signal differently: VoiceChat's frames differ by 3.4e-2 in the reference itself. A live
  stream is compared with the streaming steps.
- **VoiceChat stores bfloat16 values as F32.** The encoder and the LLM of
  `NVIDIA-NemotronLabs-VoiceChat-11B` (37.6 of 41.3 GiB) have the low 16 bits of every float at
  zero; the RNNT, the speech generator and the codec are full F32. So the stored mel filterbank
  and Hann window are the computed ones rounded to 8 bits of mantissa (2.8e-3 and 1.9e-3 of the
  peak away), and the model was trained on them: use the stored ones, not `mel_filter_bank()`.
- **Mamba-2 groups map to heads in blocks.** Head `h` reads the `B` and `C` of group
  `h / (heads / groups)`: ggml's `ssm_scan` and the CUDA kernels the models are trained with
  agree on it. A PyTorch fallback that tiles the groups (`h % groups`) computes another
  function, 0.93 away on one layer of VoiceChat's LLM (8 groups, 128 heads): a reference run
  off the GPU needs that corrected before anything is compared with it. Those kernels' dot
  products are TF32 too (1.5e-3 a layer).
- **VoiceChat's LLM weighs its input channels.** A position's input is the embedding of the
  text token before, the frame and the embedding of the tool token before, each times a
  weight of the config (`duplex_text_channel_weight`, `duplex_user_channel_weight`,
  `duplex_function_channel_weight`), and the published tool weight is 2. A plain sum is
  1.8e-1 of the input away and still gives most of the reference's tokens (2 of 252 differed
  on a 10 s case): compare the input of block 0, not only the tokens.
- **A soft-cap in a config need not be in the computation.** The subword encoder of VoiceChat's
  speech generator has `attn_logit_softcapping` 50 (the library's default for its type), but
  the library applies it only in its `eager` attention, and the model runs on PyTorch's
  `scaled_dot_product_attention`, which has none. With the soft-cap the table of the text
  tokens' embeddings is 6.3e-2 of its largest value from the reference's, without it 7.4e-7.
  Ask the reference which attention it runs before porting one.
- **`ggml_gelu` on the CPU reads a half-precision table** (`GGML_GELU_FP16`): input and output
  are rounded to F16, where CUDA's is float. Through the 28 gated-MLP blocks of VoiceChat's
  speech generator the mixture's logits came out 6.0e-4 from the reference instead of 6.4e-6,
  and a free-running conversation left the reference's audio codes at frame 10 of 125.
  `talker.cpp` composes the tanh GELU from float ops on the CPU.
- **VoiceChat's codec needs float32 products.** Its decoder ends in the phases and
  log-magnitudes of a spectrum, and the reference decodes it with TF32 off. With CUDA's
  products as they come (TF32 from 4 columns on) the samples are up to 2.8e-2 of the
  recording's peak from the reference's, nearly all of it from the two wide stages (9 and 63
  time steps a frame of codes): float32 there alone leaves 5.3e-4. `code2wav.cpp` multiplies 3
  columns at a time, which CUDA does without rounding: 1.1e-5, at 3.1 ms a frame of a
  conversation on an H100 instead of 0.9.
- **A mask does not hide what is no number.** VoiceChat's LLM and speech generator read the
  cache rows of positions a conversation does not have yet and add -1e30 to their scores, which
  gives a number exactly no weight and leaves a NaN a NaN. A conversation whose frames
  overflowed left NaN keys in its slot, and every conversation after it in that slot came out
  NaN from its first position: `reset_slot` clears the slot's rows, and a frame with a value
  that is no number is refused. A debug build stops earlier: ggml's `rms_norm` asserts on an
  input whose squares overflow.
- **ggml reads the other operand of a product with a BF16 weight as bfloat16.** The CPU does at
  any number of columns (`vec_dot_type`), CUDA from 2 on (`mmf` on tensor cores, cuBLAS past
  16); a single column there is float32 (`mmvf`). VoiceChat's LLM with its matrices in BF16 is
  on an H100 what the float32 file gives for a conversation alone in a call, 7.2e-3 from itself
  alone with 8 in a call (2.2e-3 with float32 weights), and 7.5e-3 from the reference on the
  CPU; no token changed. Only a product and `get_rows` take a BF16 weight: an `add` of an F32
  and a BF16 tensor is an operation no backend has, and the scheduler aborts on it
  (`GGML_ASSERT(*cur_backend_id != -1)`), so `VoiceChatLlm` checks the types when it is built.
  A model of random weights shows none of this: the rounding changes one of its tokens, and
  with it every position after.
- **BF16 moves VoiceChat's audio codes, not its text.** The speech generator's backbone holds
  float32 values (the LLM's are bfloat16 ones kept in float32), and what it computes picks a
  component of a mixture and then the nearest row of 31 codebooks, where one margin in six to
  ten is under 1e-3. With the backbone's matrices rounded to BF16 and both attention caches in
  BF16 (`voicechat_to_bf16.py --parts all`), the mixture's logits are 1.2e-2 from the
  reference's in place of 1.9e-4 and 5 to 14 of 100 frames have another code, on the CPU and
  on an H100 alike; the LLM's output is 1.0e-3 away and every text token stays. The attention
  cache alone in BF16 gave 2 such frames of 125. Compare a change with the float32 file.
- **A Cohere sample on the edge.** In `ja_jp-1744__row_000641` a comma flips with the last bits of
  the encoder. On CUDA without the patch `test_cohere` fails on it, alone or in a batch of 8; the
  rest of its 28 samples match. Rewriting the batch norm folding did the same with the patch.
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
