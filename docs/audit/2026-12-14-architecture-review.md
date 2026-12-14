---
type: Reference
title: "Architecture review, 2026-12-14"
description: "Records defects, repeated code, and regression checks for the stage runners, simulation, and viewer."
status: active
tags:
  - audit
  - architecture
generated:
  by: human+agent
  at: "2026-12-14T00:00:00Z"
stale_after: "2027-06-14"
---

# Architecture review, 2026-12-14

Keep the four Python packages and their [import rules](../adr/0016-package-import-layers.md).
Start code reduction with the six evolution scripts.
Fix the cache, output directory, and sandbox defects before moving the code that owns those operations.

This review covers [commit `13648c4`](https://github.com/SlyDucc/bruh/tree/13648c49e0d3fabf2ece15bd21049722ce4808b9).
Source paths in this review start at `src/evolutionary_neural_networks/` unless they name another root.
[ADR 0017](../adr/0017-shared-stage-runner.md) proposes the runner design.

## Scope and evidence

The review covered 71 Python modules (14,042 lines), 19 JavaScript modules (3,133 lines), and six evolution scripts (2,313 lines).
It examined the brain interface, physics, tasks, viewer, and tests.
The default CPU suite passed 446 tests and skipped 86.
`ruff` and the code size check passed.
The review excluded GPU runs and optional slow tests.

## Defects to fix first

### Equivalent worlds create new cache entries

`scenarios/stage_common.py:79–119` keys a global cache by the identities of the brain, configuration, and chemistry, plus the group count.
Both Stage 4 evaluators and the communication evaluator create new configurations for equivalent calls.
The cached functions keep these objects.

Three identical calls to the dam evaluator with one seed and one group produced cache sizes of 1, 2, and 3.
With one shared configuration, three more calls produced sizes of 4, 4, and 4.
All output arrays matched.
This measures cache entries. It does not measure compilation time.

Use the frozen configuration value as the key or keep one configuration per evaluator condition.
Test that equal configurations reuse one builder and that a change to `allow_place` chooses the correct configuration.

### Run files can describe different experiments

`scenarios/stage_runner.py:222–318` appends history and replaces the summary and best genome.
Two synthetic runs of one generation each used the same temporary directory.
History contained seeds 1 and 2. The summary and checkpoint contained only seed 2.

Reject a second run before the first write if the directory contains run files.
Test that all three original files stay unchanged.
Check that `--no-write` creates no files.

### Agent slots keep old rewards

In `viewer/sandbox/controls.py:190–251`, spawn and removal update bodies, kinds, and brains.
The reward array stays unchanged.
After one step, a replacement agent in slot 0 inherited the previous reward.
A reset with `preset=None` also kept the previous kind and reward in `viewer/sandbox/sim.py:304–327`.

Give one operation ownership of slot initialization.
Test removal, replacement, clearing, and reset with a known nonzero reward.
Check the first observation of the new agent and the rewards of other agents.

### A rejected command can disable physics

In `viewer/sandbox/controls.py:139–144`, the command handler writes the enabled flags before it checks the rates.
A `passes` command with eight false flags and eight zero rates raised a validation error.
All eight passes changed from enabled to disabled.

Validate both candidate tuples before assigning either one under the edit lock.
Test that invalid commands leave both tuples unchanged.

## Where to delete code

### Evolution scripts

Five scripts in `experiments/evolve/` have identical syntax trees for `main()` after removal of their docstrings.
The communication script specifies 14 outputs and flushes its last message.
The two Stage 4 scripts share 224 matching lines in blocks of at least seven lines.
The comparison ignored blank lines, lines that contain only comments, and surrounding whitespace.

Start with the shared entry point, then move the Stage 4 training and evaluation functions together.
Keep the dam and ledge layouts, rollout functions, defaults, and metric names explicit.
Use the catalog default in `matter/chemistry.py` and delete the six path exceptions in `tests/python/matter/test_catalog.py`.

### World steps and sandbox state

Compare `matter/world.py:181–243`, `scenarios/tasks/comm.py:203–235`, and `viewer/sandbox/runner.py:158–185,279–333`.
Share pure functions for food accounting, burial, and body effects where their inputs agree.
Keep the scout and listener carries separate.
Preserve sandbox edit points, the path for empty worlds, and random key order.

The four sandbox mixins share one simulation object.
A static scan found 33 attributes with assignments in multiple modules, including initialization.
Start with agent slots and pass settings.
Keep the current locking and snapshot publication order.
Compare fixed-seed state arrays and JAX compilation counts before and after each extraction.

### Smaller changes

| Area | Evidence and action |
| :--- | :--- |
| Brain initialization | `viewer/matter_sim.py:101–115` and `scenarios/stage_common.py:29–40` build the same empty observation. Share initialization and preserve the JIT boundary. |
| Viewer controls | Share integer and speed validation between the two simulations. Keep the limits for each command. |
| Camera | The viewer calls `cameraRay`. A static test still needs `screenRay`. Across 108 rays, the maximum direction component difference was less than 0.000004. Test ray behavior before removing the inverse matrix path in `web/matter/view3d/geom.js`. |
| Voxel selection | Share grid traversal between the two JavaScript pickers. Keep plane, cut, and face selection in the sandbox. |
| Import tests | Share the syntax tree resolver in `tests/python/repo/test_package_layers.py` and `tests/python/matter/test_import_layers.py`. Resolve submodules in imports such as `from evolutionary_neural_networks.matter import render`. The scan found three missing edges to `render` and one to `senses`. All 71 modules still formed an acyclic graph. |

## Stage 3 needs a separate decision

`scenarios/tasks/stage3.py:94–150` infers digging, water, and growth from material counts.
A synthetic frame with an open berm, terrace water, and one extra seed set all three flags and `chain_verified`.
The detector received no action history.
This probe establishes what the detector accepts. It gives no frequency estimate for passive changes in real runs.

The scripted gate in `scenarios/tasks/scripted_tasks.py:316–355` also checks inventory loss and a new plant.
Define which outcomes need evidence of agent actions before changing the pass rule.
Test passive changes and a successful agent sequence separately.
Keep the existing scores stable during the runner refactor.

## How to measure progress

The review estimates a net reduction of 700 to 1,100 lines in the runners.
The estimate for all areas combined is about 1,000 to 1,800 lines, excluding new tests.
Use these estimates for planning only.
For each change, count added and deleted lines across both source and experiments.
Check the outputs and the number of places that need edits when a task changes.
