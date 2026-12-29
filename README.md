# Disclaimer

lowkey i made this for fun with a bunch of agents, expect shitty broken code

# Overview

Agents with neural-network brains live in a simulated 3D world of physical materials.
The brains learn during each life, and evolution changes the brains over generations.
The goal is agents that evolve a high level of intelligence.

The main world is the 3D material world ([ADR 0012](docs/adr/0012-material-world.md)).
Agents sense, eat, build, and talk inside a voxel world of physical materials.
[ADR 0013](docs/adr/0013-matter-evolution-curriculum.md) defines the evolution stages for this world.

## Set up

Install Git, CMake 3.24 or later, and a C++20 compiler.
The installer fetches [Sim](https://github.com/SlyDucc/sim) at the commit in `pyproject.toml`.
Sim supplies the material catalog and generates worlds from presets or custom grids.
It applies physical commands, advances the world, and returns the current state.
This repository supplies the PyTorch adapter, sensors, brains, training code, and viewer.

### Python

```bash
uv sync --locked --python 3.12 --extra cpu --extra dev
```

The commands assume Linux or WSL and the `.venv/bin/` folder.

The installer builds the CPU bindings and installs PyTorch.
Check the installation with a two-agent policy.

```bash
.venv/bin/python scripts/check_sim_install.py --device cpu
```

Each brain receives the same observation fields and returns an action vector.
The training loop keeps brain memory, chooses physical commands and computes feedback.

The [matter guide](docs/reference/matter-guide.md) lists the policy calls and tensor shapes.
Use [`generate_world`](docs/reference/matter-guide.md#world-generation) to prepare a starting grid.
Pass its `cells` to `reset` to get a frame.

Read the frame fields directly or use `observe` for the sensors in this repository.
Pass `Actions(motion, interaction, signal)` to `step` to get the next frame.
Both frames contain only cells, bodies, the random key, tick and step.
For example, `frame.bodies.energy` gives each body's current reserve.

The [install check](scripts/check_sim_install.py) shows how a policy calls the environment.
See [Sim's native interface](https://github.com/SlyDucc/sim/blob/main/docs/reference/agent-interface.md)
for shapes, action indices and a link to the C++ and CUDA headers.

For an NVIDIA GPU, follow [CUDA physics](#cuda-physics).
The [integration tests](tests/python/matter/test_native.py) check the connection to Sim.
The [replay record](docs/how-to/run-matter-evolution-stages.md#read-the-result-files) identifies the software and device.

To use a local Sim checkout, add these options to the install command.
Replace `/path/to/sim` with the full path to the checkout.

```text
--reinstall-package evolutionary-neural-networks -Ccmake.define.FETCHCONTENT_SOURCE_DIR_SIM=/path/to/sim
```

Run the install command with `--reinstall-package evolutionary-neural-networks` to restore the pinned revision.

### CUDA physics

On Linux, install the CUDA 12.9 toolkit with `nvcc`.
If `nvcc` is outside `PATH`, set `CUDACXX` to its full path.
Build the CPU and CUDA code together for the local GPU.

```bash
uv sync --locked --managed-python --python 3.12 --extra cuda --extra dev \
  --reinstall-package evolutionary-neural-networks \
  -Ccmake.define.SIM_ENABLE_CUDA=ON -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=native
.venv/bin/python scripts/check_sim_install.py --device cuda
```

Use `--device cuda` for a stage run or `--gpu` for the viewer.
The stage runners use the CPU by default.
The [sandbox](docs/how-to/use-the-physics-sandbox.md#choose-a-device) can choose a free GPU automatically.

PyTorch compiles the growing brain on the first CUDA rollout.
This needs Triton and the Python headers that come with the managed Python installation.
If either is missing, the rollout uses eager PyTorch.
Set `TORCH_COMPILE_DISABLE=1` before a run to choose eager execution yourself.
Use the same setting when you replay a run.

The default brain reuses the compiled input projection and plastic readout when it gains or loses a hidden layer.
Each extra layer adds a matrix multiplication between those stages.
A new batch size, memory capacity, or sparse connection capacity can still trigger compilation.

### Measure native performance

Time the same generation on fixed inputs with the [benchmark](experiments/benchmarks/sim_physics.py).

```bash
.venv/bin/python experiments/benchmarks/sim_physics.py --device cuda --scope generation \
  --steps 4000 --reps 7 --out experiments/results/sim/generation.json
```

Use `--architecture` with `--scope generation` or with `experiments/gates/gate5_speed.py`.
Choose `growing` (the default), `gru`, `gru_memory`, `lstm`, or `transformer`.
Gate 5 passes the new population to the next generation.
See [How to profile world step speed](docs/how-to/profile-world-step-speed.md) for the timing procedure.

## Run the 3D physics sandbox

Start the sandbox server, then open the address it prints in your browser.

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --port 8091
```

Port `8080` is the viewer default port, so benchmarks and tests use port 0 or at least 8090 to avoid colliding with a running viewer.
Use `--port 8091` or a higher free port instead.
Add `--cpu` to run the sandbox on the CPU.
See [Getting started](docs/tutorials/getting-started.md) for a guided first run.

## Run matter evolution

To train and view agents in the 3D viewer, start the local server from the repository root.

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --training --port 8092
```

Open `http://127.0.0.1:8092`, open **Training** in the dock, and choose **Experiments** > **New training run**.
Choose **Tiny test** for a two-generation run.
**Training progress** shows charts of the selected run by generation, during the run and after it.

To view a saved checkpoint, choose a run, generation, and world. Click **Load training world**, then **Resume**.
For a [foraging recording](docs/reference/http-apis.md#foraging-recordings), choose a world and click **Load replay**.
See [Training controls](docs/reference/http-apis.md#training-controls) for details about playback.

To see how calls affect two foragers, [compare habitats](docs/how-to/run-matter-evolution-stages.md#compare-habitats).
Try `groves` for small outcrops, `valleys` for longer ridges, or `washes` for sandy banks.

Run a short CPU smoke check of stage 1 evolution.

```bash
.venv/bin/python experiments/evolve/stage1.py --smoke
```

The stage runners are `experiments/evolve/stage1.py`, `experiments/evolve/stage2.py`, `experiments/evolve/stage3.py`, `experiments/evolve/stage4.py`, `experiments/evolve/stage4_stepup.py`, and `experiments/evolve/comm.py`.
Each runner writes `summary.json` and `history.jsonl` into its output directory.
It saves the best genome, final champion, and full population in separate files.
See [Continue evolution](docs/how-to/run-matter-evolution-stages.md#continue-evolution) to use a saved population.
The default output directory for stage 1 is `runs/stage1/`, which Git ignores.

Run the Gate 5 speed benchmark over full evolution generations.

```bash
.venv/bin/python experiments/gates/gate5_speed.py
```

## Run the checks

Run the Python tests and the linters before you open a pull request.

```bash
.venv/bin/python -m pytest -n 3 --dist loadgroup
.venv/bin/ruff format --check . && .venv/bin/ruff check .
.venv/bin/python scripts/check_code_size.py --require-empty
.venv/bin/python scripts/gen_project_reference.py --check
.venv/bin/python scripts/gen_config_reference.py --check
vale README.md AGENTS.md CONTRIBUTING.md docs
```

The default test suite runs on the CPU.
The `vale` command needs [Vale](https://vale.sh/docs/install) and only matters for documentation edits.

## Documentation

Start at the [documentation hub](docs/index.md).
Read the [getting started tutorial](docs/tutorials/getting-started.md) for your first run.
Browse the [architecture decisions](docs/adr/) or read the [ADR lifecycle guide](docs/adr/index.md).

## License

This project uses the MIT license. Read the [LICENSE](LICENSE) file.
