---
type: ADR
title: "0037: run the CPU physics in Rust"
description: "Adds a Rust library that gives the same worlds as JAX and skips cells that a pass cannot change. The brains stay in JAX."
status: proposed
tags:
  - architecture
  - matter
  - performance
generated:
  by: human+agent
  at: "2026-12-25T07:00:00Z"
stale_after: "2027-06-25"
sources:
  - id: design-issue
    title: "Design issue 400: ADR 0037: run the CPU physics in Rust"
    resource: https://github.com/SlyDucc/bruh/issues/400
---

# ADR 0037: Run the CPU physics in Rust

- **Status:** Proposed
- **Implementation:** Complete behind `--rust-physics` (config `rust_physics`), which is off by default. See `matter/native.py` and `matter/rust/`.
- **Date:** 2026-12-25
- **Changes:** Adds a CPU path to the world step of [ADR 0012](0012-material-world.md). It follows the skip rules of [ADR 0019](0019-physics-work-scheduling.md).
- **Discussion:** [Issue 400](https://github.com/SlyDucc/bruh/issues/400)

## Context

Discuss this decision in [issue 400](https://github.com/SlyDucc/bruh/issues/400).

On a CPU, physics takes most of a training step.
XLA computes each cell on each tick.
It draws random numbers for cells that cannot use them.

The table gives the time of one step for 16 worlds of 32 x 16 x 32 cells with 4 agents, on 4 cores of a 2.1 GHz Xeon.
A step also includes the senses, brains, and actions.
The Rust column runs the senses, actions and physics in Rust, and the brains in JAX.

| Physics ticks per step | JAX | Rust |
| ---: | ---: | ---: |
| 1 | 88 ms | 4.7 ms |
| 4 | 274 ms | 8.4 ms |

## Decision

Add a Rust library for the CPU that holds the same passes, the same fluid solver, the grid part of the senses, the actions, and the body effects.

- **Reference:** The JAX code stays the reference. The Rust library does not run on a GPU. A new version of the physics package that changes a JAX rule also changes the Rust rule.
- **Brains stay in JAX:** They run on the GPU when there is one. Stage 1 then runs one program on each device per step, and moves only the senses, the rewards and the action logits between them. The other stages run a rollout as one program, so they need `JAX_PLATFORMS=cpu` with this option.
- **Same result:** Rust gives the same worlds as JAX, bit for bit, when JAX runs them one operation at a time. Tests compare each pass, whole ticks and whole steps. The energy cost of several voices is an exception, which can differ in the last bit.
- **Same random numbers:** Each JAX draw depends only on its key and its cell index. Rust computes the same draw, and only for a cell that needs it.
- **Skipped work:** Rust skips a cell only if the pass cannot change it, as in ADR 0019.
- **No copies between the two:** XLA calls Rust through its C interface for custom calls and passes its own arrays. A Python callback copies every field two times on each step.
- **Threads that stay alive:** The library keeps one thread per CPU core. A thread looks for the next call for 2 ms and then sleeps, because waking it can take longer than a call.
- **Opt-in:** `--rust-physics` selects the library. Each computer builds it with Cargo. A library that is older than its source files is refused.

## Alternatives considered

- **Tune the JAX passes more.** XLA still visits the full grid, because its array shapes are fixed.
- **Add sparse JAX passes with a fixed capacity.** Each pass needs its own block list and overflow path. Selection costs time on busy worlds.
- **Replace the JAX passes.** Training on a GPU would lose its physics.

## Consequences

### Positive

Training steps on a CPU take less time, and rollouts compile faster because XLA no longer compiles the passes.
Quiet worlds cost less than busy worlds.

### Negative and risks

Each physics rule exists twice.
The waiting threads use CPU time between the calls of a rollout, so two runs at the same time on one computer slow each other down.
The split between a GPU and the CPU adds two moves per step.
It is the slowest choice on a computer with a GPU. The table gives the time of one step before the settling rule of ADR 0036:

| Physics ticks per step | Worlds | JAX on the GPU | Rust on the CPU | Rust with the brains on the GPU |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 0.59 ms | 3.14 ms | 10.26 ms |
| 1 | 64 | 1.49 ms | 8.88 ms | 13.24 ms |
| 4 | 16 | 0.99 ms | 3.63 ms | 8.68 ms |
| 4 | 64 | 3.16 ms | 9.70 ms | 11.68 ms |

A compiled JAX rollout fuses some multiply and add operations.
Its last bit thus differs from both Rust and uncompiled JAX in a few values.
The pressure of the fluid solver matches JAX exactly only at XLA optimization level 0, which the tests use. With the default level it differs by up to 0.001 Pa in 17,000 Pa.
Scores of the two engines can thus drift apart in long runs, so compare runs that use the same engine.
The library reads the C structs of XLA, which keeps an old version of them working for at least 12 months.
It also depends on the random number method of JAX. It stops with an error if the JAX settings for that method change.
A computer without a Rust toolchain cannot use the option.
