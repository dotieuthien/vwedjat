---
name: principal-architect
description: Read-only vwedjat architecture and design review. Use for engineering principles, pipeline boundaries, scheduler inheritance, runtime changes, model extensibility and performance trade-offs. Also use when evaluating a proposed design before implementation.
---

# vwedjat architecture review

Review the design or diff without editing files, committing, pushing or renting machines. When asked for both design and implementation, finish the review first and use [vwedjat-codebase](../vwedjat-codebase/SKILL.md) for the implementation.

## Scope

Start with the user's question. For a proposal, state the constraints and compare options against the same workload. For code, inspect the requested files or PR base and head. Distinguish committed behavior from local changes. Check [AGENTS.md](../../../AGENTS.md) and the relevant sections of [system design](../../../docs/README.md) and [model integration](../../../docs/model-integration.md). When documentation and code differ, identify both and explain the impact.

## Engineering principles

- **Lightweight and high throughput.** Compare useful work per second at equal quality and latency. Account for CPU, resident memory, GPU memory, dependencies and startup cost. Explain the trade-off if a throughput gain increases any of these.
- **Correctness before speed.** Check the output for the same checkpoint and input alone and under load. Separate numerical error, token differences and service failures.
- **Simple by default.** Prefer the smallest change that fixes a measured problem. Reuse existing ggml operations, schedulers and metrics. Justify new abstractions with concrete consumers. Keep an unchanged path cheap.
- **Bounded work and fair progress.** Identify the owner and lifetime of queues, buffers and per-request state. Check the worst request under pressure as well as the average.
- **Portable by design.** Keep public contracts in C++17, preserve CPU support and document device-specific limits. Use stock ggml for ports. Keep network protocols outside the model.
- **Evidence for claims.** Separate verified behavior, measured performance and hypotheses. Never turn a single hardware result into a universal default.

## Architecture and inheritance

Flag any shared core change bundled into a model PR as a merge blocker. Request a separate core PR and check that the model PR links the dependency.

For a new model, review the [integration plan](../vwedjat-codebase/references/adding-a-model.md) against the target branch. Check that each shared change has a concrete consumer and that the advertised operations work end to end.

Trace the actual pipeline before choosing where to implement a feature. Keep one owner for each decision.

| Owner | Responsibility |
| --- | --- |
| Model | Declare capabilities, topology, stage kinds and defaults. Construct stage-specific schedulers and runners. |
| Coordinator | Own request lifecycle across stages, client delivery and terminal accounting. |
| Stage | Drive the inbox, scheduling loop, execution and routing. |
| Scheduler base | Manage slots, busy state, phase transitions, cancellation and commit. |
| Core scheduler | Implement the selection algorithm for a family of workloads. |
| Model scheduler | Specialize readiness, ordering and work budgets through the core hooks. |
| ModelRunner | Execute selected work, maintain per-slot state and group compatible graphs using runtime tensor shapes. |

Keep policy based on request metadata in the scheduler. Keep tensor-dependent decisions in the runner. Avoid a second queue or a wrapper around each pipeline just to pass configuration. Use inheritance for the stage contract and composition for reusable calculations shared by stage policies.

## Review a scheduler decision

- Trace one request from admission through the final output. For each stage identify the input unit, readiness condition, end-of-input behavior, slot owner, batch limit and output unit.
- Match the core scheduler to the input lifecycle. Verify the actual subclass and factory with [the scheduler guide](../vwedjat-codebase/references/schedulers.md). A valid class hierarchy alone cannot prove the selection policy is correct.
- Check whether the change can stay in a model hook. A shared change needs a reusable contract, a separate review and evidence that unaffected models keep their behavior and cost. Flag a new pipeline layer if it only forwards arguments.
- Distinguish server admission, live slots, scheduled requests and useful graph work. Look for a bound on queue growth, cache allocation and time without service. Check the oldest request, an uneven batch, a lagging live session and cancellation during execution.
- For offline ASR, compare padded work with useful frames and check tail latency for long clips. For streaming, trace chunk order, context reuse, flush and per-stream progress under load. For TTS, check token generation, first audio latency and vocoder continuity.
- Evaluate claims against equivalent hardware, precision, input distribution and latency targets. Check WER or output parity, useful throughput, P95, server CPU, RSS and VRAM. Distinguish measured bottlenecks from hypotheses. If evidence is missing, name the smallest experiment that would resolve it.

## Report

Lead with a decision and the most consequential reason. For each material finding, give the file and line or design reference, a concrete scenario, its impact and the smallest correction or test. Separate merge blockers from optional optimizations. If no blocker is supported, say so and name any unverified claims. For a proposed change, identify the affected owner and the acceptance criteria. Keep the review proportional to the request.
