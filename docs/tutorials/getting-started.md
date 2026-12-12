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

- Python 3.12 and `uv` on your machine.
- Install `vale` if you plan to edit documentation.

## Steps

### 1. Create the environment and install the project

Clone the repository and open the repository root.
Then create the Python environment and install the project in editable mode:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -U "jax[cuda12]" flax wandb mediapy tqdm pygame
uv pip install --python .venv/bin/python -e '.[dev]'
```

### 2. Launch the physics sandbox

Start the sandbox on port `8091` and force JAX onto the CPU:

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --port 8091 --cpu
```

Port `8080` belongs to the owner's live viewer.
Do not use port `8080` for local checks.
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
.venv/bin/python experiments/matter_evolve_stage1.py --smoke
```

The `--smoke` flag runs a tiny CPU check in under 60 seconds.
It uses a small population, a small grid, and two generations.

### 4. Inspect the output files

Open the `experiments/results/stage1/` directory.
The runner writes three files there:

- `summary.json` holds the final run summary.
- `history.jsonl` holds one JSON record per generation.
- `best_genome.npz` holds the best evolved genome.

### 5. Run the checks

Run the tests and the linters:

```bash
.venv/bin/python -m pytest
.venv/bin/ruff format --check . && .venv/bin/ruff check .
vale README.md AGENTS.md docs
```

## Appendix: the legacy JaxLife 2D world

The project also contains a legacy 2D world from JaxLife.
Read [How to run the JaxLife viewer](../how-to/run-the-jaxlife-viewer.md) to run it.
New work targets the 3D material world.

## Related documents

- Read [Architecture overview](../explanation/architecture-overview.md) to learn how the parts connect.
- Read [ADR 0012](../adr/0012-material-world.md) for the material world design.
