# Overview

Agents with neural-network brains live in a simulated 3D world of physical materials.
The brains learn during each life, and evolution changes the brains over generations.
The goal is agents that evolve a high level of intelligence.

The main world is the 3D material world ([ADR 0012](docs/adr/0012-material-world.md)).
Agents sense, eat, build, and talk inside a voxel world of physical materials.
[ADR 0013](docs/adr/0013-matter-evolution-curriculum.md) defines the evolution stages for this world.

## Set up

Each language has its own section in `AGENTS.md`.

### Python

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -U "jax[cuda12]" flax wandb mediapy tqdm pygame
uv pip install --python .venv/bin/python -e '.[dev]'
```

## Run the 3D physics sandbox

Start the physics sandbox viewer in your browser:

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --port 8091
```

Port `8080` belongs to the owner's live viewer.
Do not use port `8080` for local checks.
Use `--port 8091` or a higher free port instead.
Add `--cpu` to force JAX onto the CPU.
See [Getting started](docs/tutorials/getting-started.md) for a guided first run.

## Run matter evolution

Run a short CPU smoke check of stage 1 evolution:

```bash
.venv/bin/python experiments/matter_evolve_stage1.py --smoke
```

The stage runners are `experiments/matter_evolve_stage1.py`, `experiments/matter_evolve_stage2.py`, `experiments/matter_evolve_stage3.py`, `experiments/matter_evolve_stage4.py`, `experiments/matter_evolve_stage4_stepup.py`, and `experiments/matter_evolve_comm.py`.
Each runner writes `summary.json`, `history.jsonl`, and `best_genome.npz` into its output directory.
The default output directory for stage 1 is `experiments/results/stage1/`.

Run the gate 5 speed benchmark over full evolution generations:

```bash
.venv/bin/python experiments/matter_gate5_speed.py
```

## Run the checks

Run the Python tests and the linters before you open a pull request:

```bash
.venv/bin/python -m pytest
.venv/bin/ruff format --check . && .venv/bin/ruff check .
vale README.md AGENTS.md docs
```

PR 74 adds a code-size gate at `scripts/check_code_size.py`.
Run it on branches that include PR 74:

```bash
.venv/bin/python scripts/check_code_size.py
```

## Documentation

Start at the [documentation hub](docs/index.md).
Read the [getting started tutorial](docs/tutorials/getting-started.md) for your first run.
Architecture decisions are in the [ADR index](docs/adr/index.md).

Agents work in a three-level team.
`AGENTS.md` states the shared rules.
The mailbox protocol at `.mailbox/PROTOCOL.md` states the agent roles and the message flow.
