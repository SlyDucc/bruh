---
type: Explanation
title: "Architecture overview"
description: "Describes the 3D material world system map, data flow, and import layers."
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
One brain type serves the material world in matter mode.

```text
catalog TOML -> Chemistry -> cells -> passes -> senses -> brain
     ^                                                    |
     |                                                    v
evolution <- fitness <- bodies <- actions <- logits <- growing brain
     |
     +--> viewer pages in web/
```

## System map

| Part | Folder | Responsibility |
| :--- | :--- | :--- |
| Material world | `src/evolutionary_neural_networks/matter/` | Cells, catalog, passes, bodies, senses, and actions |
| Brains | `src/evolutionary_neural_networks/brains/` | `GrowingBrain`, plasticity, mutation, and the matter brain interface |
| Scenarios | `src/evolutionary_neural_networks/scenarios/` | Seeded ecosystems, stage tasks, and population steps |
| Matter viewer | `src/evolutionary_neural_networks/viewer/` | Material world and sandbox HTTP servers |
| Web frontend | `src/evolutionary_neural_networks/web/` | Viewer page, and CSS and JavaScript |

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

Logits feed `apply_actions` in `matter/agents/actions.py`.
Actions change cells, bodies, and energy.

Physics ticks then run on acted cells.
Burial and body effects close the step.
Effects store `reward_delta` for the next step.

Evolution closes the outer loop.
Scripts score genomes over rolled-out lives.
Fitness keeps elite genomes unchanged.
Mutation builds children for free slots.
Crossover mixes structure-aware genomes.
New genomes enter the next generation.

Scenario scripts hold stage tasks and fitness rules.
`scenarios/evolve.py` holds one population step.
Stage scripts live under `experiments/`.

Browsers sit outside the step loop.
`viewer/` servers encode snapshots to JSON.
`web/` pages render snapshots and send edits.
Sandbox edits return through `matter/sandbox/edits.py` pure functions.

## Import layers

All four Python packages under `src/evolutionary_neural_networks/` follow a strict acyclic dependency order ([ADR 0016](../adr/0016-package-import-layers.md)).
`tests/python/repo/test_package_layers.py` enforces cross-package direction, intra-package layers for `brains/`, `scenarios/`, and `viewer/`, and a global cycle check.
`tests/python/matter/test_import_layers.py` enforces the seven internal layers of `matter/`.

| Package | May import | Notes |
| :--- | :--- | :--- |
| `brains/` | None | Independent of the world, scenarios, and viewer |
| `matter/` | `brains.io` only | Only layer 6 (`world.py`) and layer 7 (`scripted/`) import `brains.io` |
| `scenarios/` | `brains/`, `matter/` | Never imports `viewer/` |
| `viewer/` | `brains/`, `matter/`, `scenarios/` | Top edge; no other package imports `viewer/` |

Inside `matter/`, a module imports its own layer and earlier layers only.
No module imports a later layer.
Passes never import other passes.

Shared helpers live in `cells.py` for passes.

Layer 1 imports no later project module.
The full graph holds no import cycle.

| Layer | Modules | Imports |
| :--- | :--- | :--- |
| 1 | `catalog/`, `schema/`, `chemistry.py` | No project modules |
| 2 | `cells.py` | Layer 1 |
| 3 | `passes/*.py` | Layers 1 and 2 |
| 4 | `step.py` | Layers 1 to 3 |
| 5 | `agents/` (`bodies.py`, `actions.py`, `senses.py`) | Layers 1 to 4 |
| 6 | `world.py` | Layers 1 to 5 and `brains/io.py` |
| 7 | `render.py`, `health.py`, the `scripted/` package, the `sandbox/` package | Layers 1 to 6 and `brains/io.py` |

Pass code names no material.
World construction finds materials by name.

The zero-build frontend under `web/matter/` keeps three informal layers: pure decode and geometry helpers (`decode.js`, `view3d/geom.js`, `view3d/math.js`), the WebGL2 renderer (`view3d/`), and the sandbox dock and editor (`sandbox/`).

## Related decisions

- [ADR 0009: group code by use](../adr/0009-group-code-by-use.md)
- [ADR 0011: intelligence roadmap](../adr/0011-intelligence-roadmap.md)
- [ADR 0012: material world](../adr/0012-material-world.md)
- [ADR 0013: matter evolution curriculum](../adr/0013-matter-evolution-curriculum.md)
- [ADR 0016: package import layers](../adr/0016-package-import-layers.md)
