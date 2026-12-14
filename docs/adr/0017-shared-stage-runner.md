---
type: ADR
title: "0017: one runner for evolution stages"
description: "Describes a shared run lifecycle with explicit task functions for training, evaluation, and checkpoint selection."
status: accepted
tags:
  - architecture
  - evolution
generated:
  by: human+agent
  at: "2026-12-14T00:00:00Z"
sources:
  - id: architecture-review
    title: "Architecture review, 2026-12-14"
    resource: ../audit/2026-12-14-architecture-review.md
  - id: adr-0016
    title: "Package import layers and acyclic dependency direction"
    resource: 0016-package-import-layers.md
stale_after: "2027-06-14"
---

# ADR 0017: one runner for evolution stages

- **Status:** Accepted
- **Implementation:** Complete. All six commands in `experiments/evolve/` pass a `StageSpec` to `run_stage`.
- **Date:** 2026-12-14

## Context

Before the migration, six scripts called `run_stage_loop` and repeated most of the work around it.
The [architecture review](../audit/2026-12-14-architecture-review.md) found that five entry points run the same code.
The scripts also constructed configurations and chose output directories in different ways.
These differences can increase cache size and mix results from separate runs.

The [stage curriculum](0013-matter-evolution-curriculum.md) needs different tasks, evaluation conditions, and pass criteria.
The [run plan](../reports/2026-12-14-next-steps.md) calls for a run manifest before the runner migration.

## Decision

Extend the existing runner in `scenarios/`.
Keep each command in `experiments/evolve/` as a small entry point that chooses a stage and passes its arguments.
Keep imports in the direction set by [ADR 0016](0016-package-import-layers.md).

| Owner | Responsibilities |
| :--- | :--- |
| Shared runner | Parse common options, check the output directory, record the manifest, initialize the population, and run generations. |
| Stage definition | Supply defaults, extra options, output width, evaluator construction, training, evaluation, and summary fields. |
| Task evaluator | Build worlds and schedules, reuse configurations, and call the JAX rollout for each condition. |
| Task scoring functions | Calculate fitness, pass criteria, and the ordered checkpoint key. |
| Shared result writer | Keep history, the best genome, and the summary together for one run. |

Use a small immutable record of values and functions to describe a stage.
Reuse the existing training and evaluation callbacks, `CheckpointOutcome`, and `StageResult`.
Pass the output width explicitly for communication.
Keep the runner outside the compiled simulation step.

### Run integrity

Before writing, check for existing run files. Refuse to mix a new run with earlier results.
Keep `--no-write` free of file changes.
Record the commit, working tree status, command, configuration hash, device, and Python, JAX, and NumPy versions.
Keep the earlier checkpoint on a tie.
A future resume command needs its own rules for restoring population and random state.

### Migration and checks

1. Add the manifest and directory checks to the current runner. Test two runs in one temporary directory.
2. Move the common entry point and catalog lookup into `scenarios/`. Keep the existing command paths.
3. Migrate the dam and step-up evaluators first. Share their evaluation of placement and learning conditions.
4. Migrate the other stages one at a time. Keep the communication trial resets and separate brain states.
5. Delete obsolete helpers and catalog path exceptions after the last caller moves.

For each stage, compare runs with the same seed and device.
Check initial genomes, key order, per-generation metrics, winning generation, and checkpoint arrays.
Exclude elapsed time and new manifest fields from equality checks.
Compare command defaults, summary keys, and JAX compilation counts.
Handle changes to scientific scoring in separate reviews.

## Alternatives considered

- **Keep separate scripts.** Each new run option or output rule needs changes in six places.
- **Use a class hierarchy.** Each stage would need to know which inherited methods run and which fields they change.
- **Describe rollouts in configuration files.** Communication and building need different array operations. A configuration language would duplicate Python control flow.

## Consequences

### Positive

- A new stage can reuse checkpoint retention and run storage.
- Tests can exercise the run lifecycle with a small synthetic evaluator.
- Task code stays near its world builder and scoring rules.

### Negative and risks

- A shared runner defect can affect every stage. Migrate in small changes with fixed-seed comparisons.
- New options can make the stage record hard to read. Keep options that only one task uses with that task.
- Repeated runs in a used directory need a new output path. This changes the current behavior for existing files.
