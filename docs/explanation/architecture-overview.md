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
| Material world | `src/evolutionary_neural_networks/matter/` | Physics, materials, bodies, senses, and actions |
| Brains | `src/evolutionary_neural_networks/brains/` | The brains, plasticity, and mutation |
| Scenarios | `src/evolutionary_neural_networks/scenarios/` | Worlds in `environments/`, goals in `tasks/`, selection in `evolution/`, stage runs in `runner/`, stage scores in `evaluation/`, and the definition of each stage in `stages.py` |
| Matter viewer | `src/evolutionary_neural_networks/viewer/` | Material world and sandbox HTTP servers |
| Web frontend | `src/evolutionary_neural_networks/web/` | Viewer page, and CSS and JavaScript |

[ADR 0009](../adr/0009-group-code-by-use.md) records the rule for the layout.
[ADR 0016](../adr/0016-package-import-layers.md) records the import layers.
