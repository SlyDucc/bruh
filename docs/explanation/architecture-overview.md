---
type: Explanation
title: "Architecture overview"
description: "Describes the 3D material world system map, data flow, and import layers."
status: active
tags:
  - architecture
generated:
  by: human+agent
  at: "2026-12-27T00:00:00Z"
stale_after: "2027-06-27"
---

# Architecture overview

[Sim](https://github.com/SlyDucc/sim) supplies the C++ and CUDA environment and its material catalog.
The build fetches the revision in `pyproject.toml` and links it into the Python extension.
The extension connects Sim to PyTorch tensors on the CPU or GPU.

## What crosses the environment boundary

A [frame](../reference/matter-guide.md) contains cells, bodies, a random key, and the tick and step counters.
Sim resets the world and places bodies. A policy can read this frame directly.
The native sensors also convert it to a spatial patch, body readings, and aim features per agent.

Each brain reads the sensors, the previous learning signal, and its own memory.
The [brain adapter](../../src/evolutionary_neural_networks/matter/world/brain_io.py) converts the scores into commands.
Sim bounds the commands, resolves conflicts, runs the physics ticks, applies body effects, and writes the next frame.
The training code keeps the brain state, measures the outcome, and decides when to reset.

## Batches

A batch adds a leading world dimension to each frame tensor.
The worlds share one set of material tables.
The brain code applies a policy to each agent with `torch.vmap`.
The native environment accepts the batch directly.

## System map

| Part | Folder | Responsibility |
| :--- | :--- | :--- |
| Sim bindings | `bindings/` | Native sensors and calls to Sim |
| Material world | `src/evolutionary_neural_networks/matter/` | Body settings, sensors, actions, and rollouts |
| Brains | `src/evolutionary_neural_networks/brains/` | The brains, plasticity, and mutation |
| Scenarios | `src/evolutionary_neural_networks/scenarios/` | Worlds in `environments/`, goals in `tasks/`, selection in `evolution/`, stage runs in `runner/`, stage scores in `evaluation/`, and the definition of each stage in `stages.py` |
| Matter viewer | `src/evolutionary_neural_networks/viewer/` | Material world and sandbox HTTP servers |
| Web frontend | `src/evolutionary_neural_networks/web/` | Viewer page, and CSS and JavaScript |

[ADR 0009](../adr/0009-group-code-by-use.md) records the rule for the layout.
[ADR 0016](../adr/0016-package-import-layers.md) records the import layers.
