---
type: ADR
title: "0015: retire the legacy 2D JaxLife stack"
description: "Retires the legacy 2D JaxLife world, training, benchmark, ES, dashboard, and vendor code so the repository serves only the 3D material world."
status: accepted
tags:
  - architecture
  - cleanup
  - material-world
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
sources:
  - id: adr-0011
    title: "ADR 0011: a roadmap to higher agent intelligence"
    resource: docs/adr/0011-intelligence-roadmap.md
  - id: adr-0012
    title: "ADR 0012: a material world with physics and chemistry"
    resource: docs/adr/0012-material-world.md
  - id: adr-0013
    title: "ADR 0013: evolution curriculum in the material world"
    resource: docs/adr/0013-matter-evolution-curriculum.md
stale_after: "2027-06-12"
---

# ADR 0015: retire the legacy 2D JaxLife stack

- **Status:** Accepted
- **Date:** 2026-12-12
- **Changes:** Supersedes [ADR 0005](0005-cooperative-ecosystem-design.md), [ADR 0007](0007-dashboard-module-architecture.md), and [ADR 0008](0008-dashboard-visual-design-and-interaction.md). Retires the 2D arena sections of [ADR 0003](0003-growing-hebbian-agents-and-environment.md) while keeping the `GrowingBrain` architecture active.

## Context

The project runs on the 3D material world from [ADR 0012](0012-material-world.md) and the curriculum from [ADR 0013](0013-matter-evolution-curriculum.md).
The repository still carries the older 2D JaxLife stack: `world/`, `train/`, `bench/`, `es/`, `dashboard/`, `metrics.py`, `snapshot.py`, the 2D viewer, the 2D dashboard frontend, legacy `brains/` files, `patches/jaxlife-*.patch`, and `vendor/jaxlife`.
An AST import-graph audit on `main` (`9676580`) shows zero imports from `matter/` into `world/`, `train/`, `bench/`, `dashboard/`, `metrics`, or `snapshot`.

The legacy stack creates three concrete costs:

1. **Test time:** 33 legacy test files account for roughly 40% of the 727-test suite and block the under-60-second CPU test target.
2. **Maintenance:** Legacy files make up more than half of `scripts/code_size_allowlist.json` and pull ongoing refactor work onto dead code.
3. **Hidden defects:** Matter evolution scripts imported `es.search.mutator`, which called legacy `growing_n_outputs(config)` and passed `n_out = 4` instead of `BRAIN_N_OUTPUTS` (`13` or `14`). That treated the first nine matter output neurons as deletable hidden slots during structural mutation.

The `dashboard/` package supports only legacy `train` and `es` runs, 2D `bench.replay` branches, and the 2D viewer.
It has zero material-world run kinds.

## Decision

The repository retires the entire legacy 2D JaxLife stack and keeps only the 3D material world, its brain package, its scenarios, and its 3D viewer.

### Packages and files deleted

- **Python packages and modules:** `world/`, `train/`, `bench/`, `es/`, `dashboard/`, `metrics.py`, `snapshot.py`.
- **Legacy viewer files:** `viewer/__main__.py`, `viewer/sim.py`, `viewer/encode.py`.
- **Legacy brain files:** `brains/actions.py`, `brains/hebbian.py`, `brains/mixed.py`, `brains/mlp.py`, `brains/reference.py`, and all non-matter JaxLife branches inside `brains/growing.py`, `brains/io.py`, and `brains/plasticity.py`.
- **Legacy frontend files:** All files under `web/` except `web/matter_viewer.html`, `web/css/tokens.css`, and `web/matter/*`.
- **Legacy tooling and experiments:** `patches/jaxlife-*.patch`, `scripts/link_jaxlife.sh`, the four legacy 2D scripts (`experiments/_ablate_social_eval.py`, `experiments/ablate_social.py`, `experiments/check_static_solver.py`, `experiments/hunt_reference.py`), and the three legacy dashboard JSON presets (`experiments/hebbian-only.json`, `experiments/hebbian-vs-lstm.json`, `experiments/lstm-only.json`).
- **Legacy tests and guides:** The 33 legacy test files and the four legacy how-to guides (`run-an-evolution.md`, `measure-agent-performance.md`, `run-the-jaxlife-viewer.md`, and `use-the-experiment-dashboard.md`).

### Surviving layout and new homes

- **`brains/mutate.py`:** Owns `growing_mutator(config)` and `growing_crosser(config, *, overlap_min=0.3)`, reading `int(config["BRAIN_N_OUTPUTS"])` so every matter output neuron stays active under structural mutation.
- **`brains/growing.py`, `brains/io.py`, `brains/plasticity.py`:** Keep `GrowingBrain` in matter mode only (`BrainObs` to `BrainAction`), with zero `vendor/jaxlife` or `agent_brains` imports. Keep Hebbian plasticity, CTRNN recurrence, structural evolution, dense and sparse RigL, synapse levels, and slots. Keep evolved hormones, STDP, predictive coding, the 2D retina, and all knockout helpers.
- **`scenarios/`:** Stays in place as a top-level package built on `matter/` and `brains/` to preserve the [ADR 0012](0012-material-world.md) import layers.
- **`viewer/`:** Keeps `viewer.matter` as the single viewer entry point, plus `device.py`, `matter_sim.py`, `sandbox_runner.py`, `sandbox_sim.py`, `sandbox_state.py`, and `server.py` (defaulting to `matter_viewer.html`).
- **History:** Keep all existing ADRs (marking superseded ones in place), `docs/reports/`, `docs/audit/`, `docs/reference/hebbian-global-signaling-papers.md`, and `experiments/results/`.

## Alternatives considered

- **Keep a minimal dashboard shell:** Rejected. With zero material-world run kinds, options, or replays, a stripped dashboard is an empty shell with ongoing test and lint overhead. Any future 3D experiment UI starts cleanly around material-world runs and `viewer.matter`.
- **Keep legacy `GrowingBrain` branches alongside matter mode:** Rejected. Dual-mode branching kept `brains/growing.py` past 1,500 lines, retained the `agent_brains` dependency, and caused the `n_out = 4` mutation bug.
- **Move `scenarios/` into `matter/`:** Rejected. That breaks the ADR 0012 import-layer hierarchy (`matter/test_import_layers.py`) and adds churn across active curriculum work with no gain.

## Consequences

### Positive

- Cuts roughly 40% of tests and more than half of `scripts/code_size_allowlist.json` immediately.
- Deletes the `vendor/jaxlife` checkout and patch step from local and remote GPU setup (`scripts/setup_remote.sh`).
- Fixes the silent `n_out = 4` structural mutation bug across all material-world evolution scripts.
- Leaves one clear package graph: `matter/`, `brains/`, `scenarios/`, `viewer/`, and `web/matter/`.

### Negative and risks

- Old 2D JaxLife experiments cannot run on `main`; reproducing them needs checking out commit `9676580` or earlier.
- Deleting `tests/python/test_growing.py` drops legacy tests of `GrowingBrain` mechanisms, so retirement adds a fast matter-mode unit test suite (`tests/python/test_growing_brain.py`) to keep full mechanism coverage.
