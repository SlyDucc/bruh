---
type: Tutorial
title: "Getting started"
description: "Shows how to set up the project, run the 3D physics sandbox, and run a short matter evolution smoke check for the first time."
status: active
tags:
  - tutorial
  - getting-started
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
stale_after: "2027-05-30"
---

# Getting started

## Learning goal

Set up a local copy of the project.
Run the 3D material world physics sandbox in the browser.
Run a short matter evolution smoke check on the CPU.
Read the files that the smoke check writes.

## Prerequisites

- Git, Python 3.12, and `uv` on your machine.
  Git fetches the [physics package](https://github.com/SlyDucc/matter-physics) during installation.
- Install [Vale](https://vale.sh/docs/install) only if you plan to edit documentation.

## Steps

### 1. Create the environment and install the project

Clone the repository and open the repository root.
Then create the Python environment and install the project in editable mode:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e '.[dev]'           # CPU
uv pip install --python .venv/bin/python -e '.[dev,cuda]'      # NVIDIA GPU instead (Linux)
```

Without `uv`, use plain `pip`: `python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'`.
The commands assume Linux or WSL and the `.venv/bin/` folder.
macOS works for the CPU install. The NVIDIA install has no macOS test yet.

### 2. Launch the physics sandbox

Start the sandbox on port `8091` and force JAX onto the CPU:

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --port 8091 --cpu
```

Port `8080` is the viewer default port. Tests and benchmarks use port 0 or at least 8090 to avoid colliding with a running viewer.
Open http://localhost:8091 in your browser.

The sandbox starts paused on the `empty` preset.
Choose a preset from the preset loader in the browser, for example `ecosystem`.
Choose a material from the palette and place it in the world.
Spawn an agent in the world.
Press play to run the simulation.

Read [How to use the physics sandbox](../how-to/use-the-physics-sandbox.md) for the full controls.

### 3. Run a short evolution smoke check

Stop the sandbox server.
Then run the stage 1 smoke check:

```bash
JAX_PLATFORMS=cpu .venv/bin/python experiments/evolve/stage1.py --smoke
```

The `--smoke` flag runs a tiny CPU check in under 60 seconds.
It uses a small population, a small grid, and two generations.

### 4. Inspect the output files

Open the `runs/stage1/` directory.
Git ignores the `runs/` folder.
The runner writes five files there.

- `summary.json` holds the final run summary.
- `history.jsonl` holds one JSON record per generation.
- `best_genome.npz` holds the best evolved genome.
- `last_genome.npz` holds the final generation’s champion.
- `population.npz` holds the full final population and its selection scores.

### 5. Run the checks

Run the tests and the linters.
The default test suite runs on the CPU only, because bit-exact tests fail on a GPU:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 3 --dist loadgroup
.venv/bin/ruff format --check . && .venv/bin/ruff check .
vale README.md AGENTS.md CONTRIBUTING.md docs
```

## Related documents

- Read [Architecture overview](../explanation/architecture-overview.md) to learn how the parts connect.
- Read [ADR 0012](../adr/0012-material-world.md) for the material world design.
