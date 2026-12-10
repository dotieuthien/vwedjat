---
name: self-review
description: >
  Review your own vwedjat branch before opening or updating a PR: checks the whole
  diff against AGENTS.md (conventions, weights, porting, verification), builds and runs
  the tests, and reports what to fix now versus what to raise with the reviewer.
  Report only; does not edit files, commit or push.
---

# Self-review

Review the branch as a maintainer would, against the rules in `AGENTS.md`. Read
`AGENTS.md` now rather than relying on a remembered copy; for the areas the diff
touches, also read the matching README sections ("How it works", "Development").

## 1. Get the diff

```sh
git fetch upstream 2>/dev/null; git diff upstream/main...HEAD   # or main...HEAD
git log --oneline upstream/main..HEAD
```

Review every changed file, including tests, CMake, README and docs.

## 2. Build and test

```sh
cmake --build --preset cpu-debug 2>&1 | grep -E "warning|error"
ctest --preset cpu-debug
```

If the diff touches weights or a model and `models/` has the checkpoint, also run the
real-checkpoint test (`VWEDJAT_TEST_NEMOTRON=...`, see AGENTS.md). Paste the results
into the report; a check you did not run goes under "Not run".

## 3. Check the diff

For each item, cite `file:line` and the rule it breaks.

- **Correctness:** wrong results, crashes, undefined behavior, leaks of ggml contexts or
  buffers (also when an exception is thrown halfway), data races between stage threads.
- **Checks:** new checkpoint handling still refuses missing, mis-shaped, truncated and
  unused tensors and unsupported variants; nothing was loosened just to make a file load.
- **Shapes:** declared in ggml order and derived from hparams, not hard-coded.
- **Tests:** new behavior has a test that would fail without the change; tests check
  what they claim (e.g. a count read from the file header proves nothing about loading).
- **Conventions:** sglang-omni names; error types and messages; `// TODO:` for unfinished
  code; public vs internal headers; no WAV or HTTP in the engine.
- **Porting:** license headers kept; stock-ggml path only; parity evidence recorded
  (reference commit, checkpoint, input, commands).
- **Portability:** builds on GCC, Clang and MSVC (no VLAs, no GNU extensions, no
  POSIX-only calls outside guarded code, no symlinks).
- **Docs:** README status, roadmap and commands still true after the change; new
  pitfalls added to AGENTS.md.
- **Hygiene:** no scratch files, dumps or conversation references in comments.

Do not report pure style, and do not invent issues: drop anything you cannot point to
in the code or show with a command.

## 4. Report

- **Fix before the PR**: numbered; each with `file:line`, what is wrong, a concrete
  failing case, and the fix.
- **Raise with the reviewer**: judgment calls and known gaps, worded so they can go in
  the PR description.
- **Verified**: the commands run and their results; **Not run**: the rest.
- **Verdict**: READY or NEEDS CHANGES.

Iterate with the author until the verdict is READY. Then suggest putting "Verified",
"Not run" and the reviewer items in the PR description; never commit the report.
