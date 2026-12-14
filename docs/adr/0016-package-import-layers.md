---
type: ADR
title: "0016: package import layers and acyclic dependency direction"
description: "Extends import-layer enforcement from matter to all four Python packages and enforces a global acyclic import graph."
status: accepted
tags:
  - architecture
  - layers
  - imports
generated:
  by: human+agent
  at: "2026-12-14T00:00:00Z"
sources:
  - id: adr-0009
    title: "ADR 0009: group code by use, and one frontend folder"
    resource: 0009-group-code-by-use.md
  - id: adr-0012
    title: "ADR 0012: the material world"
    resource: 0012-material-world.md
  - id: adr-0015
    title: "ADR 0015: retire the legacy 2D JaxLife stack"
    resource: 0015-retire-legacy-2d-jaxlife-stack.md
stale_after: "2027-06-14"
---

# ADR 0016: package import layers and acyclic dependency direction

- **Status:** Accepted
- **Date:** 2026-12-14
- **Changes:** Extends [ADR 0012](0012-material-world.md) section 9 from `matter/` to the full `evolutionary_neural_networks` package.

## Context

[ADR 0012](0012-material-world.md) section 9 defined seven strict import layers inside `matter/` and enforced them in `tests/python/matter/test_import_layers.py`.
That test prevented import cycles and downward-only violations inside `matter/`, but it did not cover `brains/`, `scenarios/`, `viewer/`, or the import edges between packages.

Without package-wide enforcement, two real circular imports entered the tree:

- `brains/growing/__init__.py` imported `brains/mutate.py`, while `brains/mutate.py` imported `brains/growing/config.py`. Importing `brains.mutate` alone failed with a circular-import error.
- `viewer/sandbox/controls.py` imported `viewer/sandbox/state.py`, while `viewer/sandbox/state.py` imported `_check_int` back from `viewer/sandbox/controls.py` inside a method body.

The codebase needs one simple, machine-checked dependency direction across all four packages without adding runtime indirection or wrapper layers that slow JAX tracing.

## Decision

The four Python packages under `src/evolutionary_neural_networks/` follow a strict directed acyclic graph.

### Top-level package direction

| Package | May import | Rule |
| :--- | :--- | :--- |
| `brains/` | None | Core brain and plasticity code stays independent of the world, scenarios, and viewer. |
| `matter/` | `brains.io` only | Only layer 6 (`world.py`) and layer 7 (`scripted/`) import `brains.io`. `matter/` never imports `brains.growing`, `brains.mutate`, `brains.genome_io`, `scenarios/`, or `viewer/`. |
| `scenarios/` | `brains/`, `matter/` | Scenarios compose worlds, tasks, and evolution steps. They never import `viewer/`. |
| `viewer/` | `brains/`, `matter/`, `scenarios/` | The viewer sits at the top edge. No other package imports `viewer/`. |

### Intra-package layers

- **`matter/`** keeps its seven layers from [ADR 0012](0012-material-world.md), enforced by `tests/python/matter/test_import_layers.py`.
- **`brains/`** uses six layers: (1) `__init__`, `io`, `plasticity`; (2) `growing/config`; (3) `growing/step`, `growing/synapses`; (4) `growing/brain`; (5) `growing/__init__`; (6) `mutate`, `genome_io`.
- **`scenarios/`** uses three layers: (1) `__init__`, `evolve`, `grid_ops`, `stage_common`, `tasks/ecosystem`; (2) task modules under `tasks/`; (3) `tasks/__init__`, `sweep_params`, `stage_runner`.
- **`viewer/`** uses five layers: (1) `__init__`, `device`, `server`, `sandbox/__init__`, `sandbox/presets`, `sandbox/publish`; (2) `sandbox/state`, `sandbox/runner`; (3) `sandbox/controls`; (4) `matter_sim`, `sandbox/sim`; (5) `matter`.

### Machine enforcement

`tests/python/repo/test_package_layers.py` parses every `.py` file under `src/evolutionary_neural_networks/` with `ast` and checks four invariants:

1. Every top-level package appears in the declared table.
2. Every cross-package import obeys the earlier table, and `matter/` imports only `brains.io`.
3. Every module in `brains/`, `scenarios/`, and `viewer/` appears in its layer map and imports only its own layer or earlier layers.
4. The full package import graph has no cycle, including Python's implicit package `__init__.py` load edges.

## Alternatives considered

- **Introduce a separate `ports/` abstraction package and composition root:** Rejected. Plain directional imports enforced by an AST test give the same boundary safety with zero runtime overhead and no extra boilerplate around JAX `jit` and `vmap` functions.
- **Keep import checks limited to `matter/`:** Rejected. Two circular imports already grew outside `matter/`, and upcoming search and brain changes touch `brains/` and `scenarios/` directly.

## Consequences

### Positive

- Every new Python module under `src/evolutionary_neural_networks/` must take an explicit place in the layer map.
- Standalone imports of any module (such as `evolutionary_neural_networks.brains.mutate`) cannot break from hidden `__init__.py` cycles.
- The check runs in milliseconds with the Python standard library only.

### Negative and risks

- Adding or moving a module under `src/evolutionary_neural_networks/` needs a one-line update to the layer table in `tests/python/repo/test_package_layers.py`.
