---
type: ADR
title: "0018: typed brain configuration, edge I/O, one sandbox owner, and agent action events"
description: "Proposes four boundary rules from a Domain-Driven Hexagon comparison: a frozen brain configuration, file I/O at the edges, one sandbox state owner, and action events for Stage 3."
status: accepted
tags:
  - architecture
  - layers
generated:
  by: human+agent
  at: "2026-12-14T19:00:00Z"
sources:
  - id: domain-driven-hexagon
    title: "Domain-Driven Hexagon (Sairyss)"
    resource: https://github.com/Sairyss/domain-driven-hexagon
  - id: adr-0016
    title: "ADR 0016: package import layers and acyclic dependency direction"
    resource: 0016-package-import-layers.md
  - id: adr-0017
    title: "ADR 0017: one runner for evolution stages"
    resource: 0017-shared-stage-runner.md
  - id: architecture-review
    title: "Architecture review, 2026-12-14"
    resource: ../audit/2026-12-14-architecture-review.md
stale_after: "2027-06-14"
---

# ADR 0018: typed brain configuration, edge I/O, one sandbox owner, and agent action events

- **Status:** Accepted. Amended by ADR 0031
- **Date:** 2026-12-14
- **Changes:** Adds rules on top of [ADR 0016](0016-package-import-layers.md) and [ADR 0017](0017-shared-stage-runner.md). It does not change the package import table.

## Context

The [Domain-Driven Hexagon](https://github.com/Sairyss/domain-driven-hexagon) guide combines domain-driven design, ports and adapters, and clean architecture.
A comparison with `main` at commit `7a5737f` found that the project already follows the parts of the guide that fit a JAX simulation:

- [ADR 0016](0016-package-import-layers.md) sets one dependency direction, and an `ast` test enforces it.
  `brains/` and `matter/` hold the domain, `scenarios/` holds the application layer, and `viewer/` and `experiments/evolve/` are the adapters.
- `brains/io.py` (`BrainObs`, `BrainAction`) is a narrow contract between the world and the brain.
- After [ADR 0017](0017-shared-stage-runner.md), each script in `experiments/evolve/` has 88 to 96 lines and passes a `StageSpec` to the shared runner.

The comparison also found four gaps.

1. **The brain configuration is a dictionary of strings.**
   `GrowingBrain(config: dict)` and its helpers read 35 `config["BRAIN_*"]` and `config.get("GROW_*", default)` calls across 9 modules.
   Defaults are in more than one place. For example, `lifetime_rigl_enabled` in `brains/growing/config.py` defaults to `True`, and `matter_brain_config` in `brains/io.py` sets `False`.
   A misspelled key gives the default value and no error.
   `scenarios/stage_common.py` keys its builder cache with `id(brain)`, so two equal configurations make two cache entries.
2. **The core does file and process I/O.**
   `scenarios/stage_runner.py` builds `argparse` parsers, writes `history.jsonl` and `summary.json`, and saves `best_genome.npz`.
   `scenarios/run_manifest.py` runs `git`.
   `brains/genome_io.py` reads and writes `.npz` files.
   `matter/schema/materials.py` opens TOML files.
   The guide puts these operations in adapters at the edge.
3. **The sandbox state has no single owner.**
   `SandboxSimulation` in `viewer/sandbox/sim.py` combines four mixins that read and write the same attributes.
   The [architecture review](../audit/2026-12-14-architecture-review.md) found 33 attributes that more than one module assigns.
   Two defects came from this structure: stale agent rewards after a slot change, and pass flags that changed before validation.
   PR #165 fixed both defects, but the structure that allowed them is still there.
4. **Stage 3 has no record of agent actions.**
   `stage3_flags` in `scenarios/tasks/stage3.py` infers digging, water, and growth from material counts.
   The review showed that a passive change of material can set `chain_verified`.
   The guide records important changes as domain events, so that a rule can check what happened and not only the result.

The guide also says that small, data-centric projects must not copy every pattern.
JAX code runs under `jit` and `vmap` on arrays.
Entities with identity, repositories, data transfer object mappers, and command and query buses would add code and slow tracing.
They would not prevent a known defect.
[ADR 0016](0016-package-import-layers.md) rejected a `ports/` package for the same reason.

## Decision

Adopt four rules. Each rule has its own pull request.
Keep the package import table from [ADR 0016](0016-package-import-layers.md).

### 1. A frozen brain configuration

- Add `BrainConfig`, a frozen dataclass, in `brains/`. Give each `BRAIN_*` and `GROW_*` key a typed field with one default.
- Check ranges in `__post_init__`. For example, `hormones` must be 0 or more, and `n_outputs` must be 1 or more.
- `BrainConfig.from_dict` reads a saved dictionary. It ignores unknown legacy keys, as `GrowingBrain` does now, so that old checkpoints still load.
  `BrainConfig.to_dict` writes the same key names, so that the `.npz` format does not change.
- Fill missing keys in the current order. `load_init_genome` in `scenarios/stage_runner.py` puts the saved keys on top of the stage defaults, and only then does the code make a `BrainConfig`.
  Thus a checkpoint with no `GROW_LIFETIME_RIGL` key gets `False` from `matter_brain_config` in a matter run.
  The field defaults of `BrainConfig` apply only to keys that are missing from both dictionaries.
  Do not apply the field defaults before the overlay, because that can silently change learning.
- Add a legacy checkpoint fixture that has no `GROW_LIFETIME_RIGL` key.
  Compare the effective settings and a fixed-seed rollout before and after the migration.
- `GrowingBrain`, `mutate`, and `genome_io` take a `BrainConfig`. The helper functions in `brains/growing/config.py` become fields or properties.
- Change the brain part of the builder cache key in `scenarios/stage_common.py`.
  The cached builder calls `brain.initialize_carry`, so an equal configuration alone does not make two builders interchangeable.
  For a brain whose configuration fully sets its initialization, such as `GrowingBrain`, use `(type(brain), brain_config)`.
  For other brains, such as `_StubBrain` in `tests/python/scenarios/test_perf_rollout.py`, keep `id(brain)`.
  Keep the world configuration, the chemistry, and the group count in the key.
- Test that equal configurations share one cache entry, and that different carry implementations do not share a builder.
  Test that every saved checkpoint in the test data loads, and that a misspelled keyword argument raises `TypeError`.

### 2. File I/O at the edges

- Move run storage out of `stage_runner.py` into one result writer in `scenarios/`. The runner calls the writer through a small `Protocol` with four separate operations: `reserve`, `append_row`, `save_checkpoint`, and `write_summary`.
- Keep `save_checkpoint` apart from `write_summary`.
  `run_stage_loop` saves the checkpoint at each strict improvement. `build_summary` needs the final evaluation, which can occur many generations later.
  If one operation did both writes, a run that stops early could lose its best checkpoint.
- Runner tests can use a test writer that keeps rows in memory.
  Also keep a file system test that stops a run after an improvement and then reads the saved checkpoint.
- Move `add_common_stage_args` and option parsing to the entry point. The runner takes a typed run options record, not an `argparse.Namespace`.
- Keep `genome_io.py` in `brains/`. It is the only reader of its own file format, and a move would not delete a dependency.
- Keep catalog loading in `matter/schema/`. The catalog is data that defines the domain, and the parse step validates it.
- Keep `run_manifest.py` in `scenarios/`, but let only the result writer call it.

### 3. One owner for sandbox state

- Replace the four mixins with one `SandboxState` object that owns agent slots, rewards, kinds, brains, and pass settings.
  Each change goes through a method that validates first and then assigns, under the existing edit lock.
- Change the runner, controls, and publisher into collaborators that receive the state object. They do not inherit from it.
- Keep the current lock order, snapshot publication order, and random key order.
- Test: a fixed-seed run gives the same state arrays and the same number of JAX compilations before and after the change.

### 4. Agent action events for Stage 3

- In the Stage 3 rollout, record successful actions for each world from the action results in `matter/agents/actions.py`.
  Carry the records as arrays in the `lax.scan` carry. Do not use Python objects or callbacks.
- Qualify each action by its target, its material, and its order before the rollout counts it:
  - A dig counts only if its target cell is in the berm mask.
  - A seed placement counts only if its target cell is on the terrace. A later sprout is a separate event that needs an earlier counted placement in the same cell.
  - A step in the chain counts only after the steps before it.
- `stage3_flags` credits a step only when a qualified action matches it. A material change with no matching action does not set a flag.
  For example, a dig at another place followed by a passive berm collapse does not set the dig flag.
- Test three cases separately: no actions with passive changes, unrelated successful actions with passive changes, and a scripted agent sequence.
- This rule changes scientific scoring. Review it apart from rules 1 to 3, and compare Stage 3 results before and after.

### Order

Do rule 1 first, because rules 2 and 4 pass the configuration.
Rules 2 and 3 are independent.
Do rule 4 last, after the Stage 3 pass criteria have a separate review, as the [architecture review](../audit/2026-12-14-architecture-review.md) asks.

## Alternatives considered

- **Adopt the full guide.** Entities, repositories, mappers, and command and query buses do not fit array code under `jit`. The guide itself advises against them for small projects. Rejected.
- **Use `TypedDict` for the brain configuration.** This gives type hints but no runtime check, no single default, and no hashable cache key. Rejected.
- **Keep run storage in the runner.** This is simple, but the runner tests then need the file system, and every new output option changes the loop. Rejected.
- **Use events from Python callbacks in the rollout.** `jax.debug.callback` or host callbacks slow the compiled step and change compilation. Rejected in favor of count arrays in the carry.
- **Keep the mixins and add more tests.** Tests catch known defects, but each new attribute can again have more than one writer. Rejected.

## Consequences

### Positive

- A misspelled or out-of-range brain setting fails at once.
- Equal brain configurations share one compiled builder.
- The runner loop does not depend on the file system or on `argparse`, so tests can use a fast writer in memory.
- One object owns each sandbox invariant.
- Stage 3 credits only steps that agents did.

### Negative and risks

- Rule 1 touches every module that builds a brain. Old checkpoints need a load test for each saved format.
- Rule 3 changes the class that the viewer server uses. A defect can break the sandbox page.
- Rule 4 can lower Stage 3 scores for genomes that passed because of passive changes. Compare results before and after.
- Each new module needs a line in the layer table of `tests/python/repo/test_package_layers.py`.
