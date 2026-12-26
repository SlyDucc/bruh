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

The [Sim repository](https://github.com/SlyDucc/sim) contains the physics engine.
The dependency in `pyproject.toml` pins the engine and its catalog to one commit.
Python imports the engine as `matter_physics`.
Older physics imports under `evolutionary_neural_networks.matter` still work.

Each world step resolves agent actions, calls `run_ticks` with the updated cells, then applies body effects.
The engine reads the chemistry tables, random key, tick number, and pass schedule.
Sim runs the default passes in C++ on the CPU or in CUDA when you load the GPU library.
It also includes a JAX implementation for comparison.
It returns the new cells as JAX arrays.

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
| Physics engine | `matter_physics/` | Catalog, chemistry, cells, physics passes, CUDA kernels, and tick schedule |
| Material world | `src/evolutionary_neural_networks/matter/` | Bodies, senses, actions, and world steps |
| Brains | `src/evolutionary_neural_networks/brains/` | The brains, plasticity, and mutation |
| Scenarios | `src/evolutionary_neural_networks/scenarios/` | Worlds in `environments/`, goals in `tasks/`, selection in `evolution/`, stage runs in `runner/`, stage scores in `evaluation/`, and the definition of each stage in `stages.py` |
| Matter viewer | `src/evolutionary_neural_networks/viewer/` | Material world and sandbox HTTP servers |
| Web frontend | `src/evolutionary_neural_networks/web/` | Viewer page, and CSS and JavaScript |

[ADR 0009](../adr/0009-group-code-by-use.md) records the rule for the layout.
[ADR 0016](../adr/0016-package-import-layers.md) records the import layers.
