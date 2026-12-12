---
type: Explanation
title: "Architecture overview"
description: "Describes the 3D material world system map, data flow, import layers, and the legacy JaxLife 2D stack."
status: active
tags:
  - architecture
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
stale_after: "2027-06-12"
---

# Architecture overview

This document maps the current system.
The 3D material world holds the center.
Legacy JaxLife parts stay for comparison runs.
One brain type serves both worlds in matter mode.

```text
catalog TOML -> Chemistry -> cells -> passes -> senses -> brain
     ^                                                    |
     |                                                    v
evolution <- fitness <- bodies <- actions <- logits <- growing brain
     |
     +--> viewer and dashboard pages in web/
```

## System map

| Part | Folder | Responsibility |
| :--- | :--- | :--- |
| Material world | `src/evolutionary_neural_networks/matter/` | Cells, catalog, passes, bodies, senses, and actions |
| Brains | `src/evolutionary_neural_networks/brains/` | `GrowingBrain`, baselines, and the matter brain interface |
| Scenarios | `src/evolutionary_neural_networks/scenarios/` | Seeded ecosystems, stage tasks, and population steps |
| Evolution search | `src/evolutionary_neural_networks/es/` | Direct selection for legacy arenas |
| Matter viewer | `src/evolutionary_neural_networks/viewer/` | Material world and sandbox HTTP servers |
| Dashboard | `src/evolutionary_neural_networks/dashboard/` | Experiment editor, run control, and replay jobs |
| Web frontend | `src/evolutionary_neural_networks/web/` | Dashboard pages, viewer pages, and CSS and JavaScript |

Code groups by use, next to the code that uses it.
[ADR 0009](../adr/0009-group-code-by-use.md) records the layout rule.
Frontend files live in one `web/` folder.

Servers hold Python logic only.
Pages and modules live with the other server code.

## Data flow

Catalog files hold materials as data.
`compile_catalog` in `matter/chemistry.py` builds `Chemistry` arrays.
`initial_cells` in `matter/cells.py` builds the first grid.
Scenarios build task worlds from cells.

Physics passes run in `matter/step.py`.
Pass order reads move, support, react, heat, fire, charge, life, fields.

One agent step joins physics and brains in `matter/world.py`.
Senses read a forward patch per body.
`BrainObs` carries spatial, scalar, and aim inputs.
`GrowingBrain` applies under `jax.vmap` per body.

Logits feed `apply_actions` in `matter/actions.py`.
Actions change cells, bodies, and energy.

Physics ticks then run on acted cells.
Burial and body effects close the step.
Effects store `reward_delta` for the next step.

Evolution closes the outer loop.
Scripts score genomes over rolled-out lives.
Fitness keeps elite genomes unchanged.
Mutation builds children for free slots.
Crossover mixes structure-aware genomes in legacy search.
New genomes enter the next generation.

Scenario scripts hold stage tasks and fitness rules.
`scenarios/evolve.py` holds one population step.
Stage scripts live under `experiments/`.

Browsers sit outside the step loop.
`viewer/` servers encode snapshots to JSON.
`web/` pages render snapshots and send edits.
Sandbox edits return through `matter/sandbox.py` pure functions.
The dashboard starts experiment processes.

The dashboard never imports JAX in its server.

Run pages read result files from disk.

## Import layers

The `matter/` package follows seven layers.
`tests/python/matter/test_import_layers.py` enforces the rules.
A module imports its own layer and earlier layers only.
No module imports a later layer.
Passes never import other passes.

Shared helpers live in `cells.py` for passes.

Layer 1 imports no later project module.
The full graph holds no import cycle.

| Layer | Modules | Imports |
| :--- | :--- | :--- |
| 1 | `catalog/`, `schema.py`, `chemistry.py` | No project modules |
| 2 | `cells.py` | Layer 1 |
| 3 | `passes/*.py` | Layers 1 and 2 |
| 4 | `step.py` | Layers 1 to 3 |
| 5 | `bodies.py`, `actions.py`, `senses.py` | Layers 1 to 4 |
| 6 | `world.py` | Layers 1 to 5 and `brains/` |
| 7 | `render.py`, `health.py`, `scripted.py`, `scripted_build.py`, `scripted_comm.py`, `sandbox.py` | Layers 1 to 6 |

The `brains/` package counts as layer 5.
Layer 6 `world.py` may import `brains/io.py`.
Matter mode reads `BrainObs` and writes logits.
Matter mode imports no `vendor/jaxlife` code.

`GrowingBrain` imports JaxLife conversion lazily.
The lazy import stays inside the legacy path only.

Pass code names no material.
World construction finds materials by name.

## Legacy stack

Legacy parts run the 2D JaxLife world.
The upstream simulator lives in `vendor/jaxlife`.
That folder holds a local checkout outside version control.
Local fixes live as patches in `patches/`.
Four patches cover tree mapping, reproduction, metrics, wrapped view, and arena speed.
New work centers on the material world.

Legacy entry points stay for old results and replays.

| Part | Folder | Responsibility |
| :--- | :--- | :--- |
| World setup | `src/evolutionary_neural_networks/world/` | JaxLife config, food rules, and step wiring |
| Trainer | `src/evolutionary_neural_networks/train/` | Open-world runs with snapshots and bench scores |
| Benchmark | `src/evolutionary_neural_networks/bench/` | Arenas, held-out seeds, scores, and replays |
| Upstream simulator | `vendor/jaxlife` | JaxLife agents, terrain, and birth rules |

Open-world training chooses agents inside the world.
Children copy parent genomes at reproduction.
The trainer saves snapshots at fixed steps.
Each snapshot scores on a held-out benchmark.
Direct selection scores each genome in an arena.
Arenas hold one agent under test and no births.

Fresh training seeds rotate per generation.
Held-out seeds `0` to `31` score final genomes only.

## Related decisions

- [ADR 0009: group code by use](../adr/0009-group-code-by-use.md)
- [ADR 0011: intelligence roadmap](../adr/0011-intelligence-roadmap.md)
- [ADR 0012: material world](../adr/0012-material-world.md)
- [ADR 0013: matter evolution curriculum](../adr/0013-matter-evolution-curriculum.md)
