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

Sim resets worlds and places agents. A frame holds cells, bodies, the random key, tick and step.
An agent can read the frame directly. The [sensors](../../bindings/sim/observe.h) here project it into arrays.
Each brain reads those arrays and its previous training signal, updates its memory and returns action scores.

The [brain adapter](../../src/evolutionary_neural_networks/matter/world/brain_io.py) chooses physical commands.
Sim bounds the commands, resolves conflicts, runs the physics ticks and applies body effects.
It writes only the next frame. The training code computes feedback and decides when to reset.
The [replay tests](../../tests/sim/test_agent_io.py) load the JAX reference from a separate checkout.

```text
catalog TOML -> Chemistry -> reset -> frame -> sensors -> brain
                                       ^  |                 |
                                       |  v                 v
                                       |  training       commands
                                       |                    |
                                       +------ step <-------+
```

## System map

| Part | Folder | Responsibility |
| :--- | :--- | :--- |
| Sim bindings | `bindings/sim/`, `src/sim/` | Catalog, array layouts, native sensors, and physics calls |
| Material world | `src/evolutionary_neural_networks/matter/` | Body settings, sensors, actions, and rollouts |
| Brains | `src/evolutionary_neural_networks/brains/` | The brains, plasticity, and mutation |
| Scenarios | `src/evolutionary_neural_networks/scenarios/` | Worlds in `environments/`, goals in `tasks/`, selection in `evolution/`, stage runs in `runner/`, stage scores in `evaluation/`, and the definition of each stage in `stages.py` |
| Matter viewer | `src/evolutionary_neural_networks/viewer/` | Material world and sandbox HTTP servers |
| Web frontend | `src/evolutionary_neural_networks/web/` | Viewer page, and CSS and JavaScript |

[ADR 0009](../adr/0009-group-code-by-use.md) records the rule for the layout.
[ADR 0016](../adr/0016-package-import-layers.md) records the import layers.
