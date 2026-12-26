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

The [Sim repository](https://github.com/SlyDucc/sim) contains the C++ and CUDA environment.
The build fetches the commit in `pyproject.toml` and links the JAX bindings to Sim.
Python imports these bindings as `sim`.
Older physics imports under `evolutionary_neural_networks.matter` still work.

Sim resets worlds, places agents, and projects the scene into sensor arrays.
Each brain reads the sensors and the previous reward, updates its own memory, and returns an action array.
Sim bounds the actions, resolves conflicts, runs the physics ticks, and applies body effects.
The next frame, rewards, and terminal flags stay on the device.
The [replay tests](../../tests/sim/test_agent_io.py) load the JAX reference from a separate checkout.

```text
catalog TOML -> Chemistry -> reset -> frame -> observe -> brain
                                        ^                   |
                                        |                   v
evolution <- fitness <- rewards <----- step <----------- actions
```

## System map

| Part | Folder | Responsibility |
| :--- | :--- | :--- |
| Sim bindings | `bindings/sim/`, `src/sim/` | Catalog, array layouts, pass scheduling, and native calls |
| Material world | `src/evolutionary_neural_networks/matter/` | Body settings, sensors, actions, and rollouts |
| Brains | `src/evolutionary_neural_networks/brains/` | The brains, plasticity, and mutation |
| Scenarios | `src/evolutionary_neural_networks/scenarios/` | Worlds in `environments/`, goals in `tasks/`, selection in `evolution/`, stage runs in `runner/`, stage scores in `evaluation/`, and the definition of each stage in `stages.py` |
| Matter viewer | `src/evolutionary_neural_networks/viewer/` | Material world and sandbox HTTP servers |
| Web frontend | `src/evolutionary_neural_networks/web/` | Viewer page, and CSS and JavaScript |

[ADR 0009](../adr/0009-group-code-by-use.md) records the rule for the layout.
[ADR 0016](../adr/0016-package-import-layers.md) records the import layers.
