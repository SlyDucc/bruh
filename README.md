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

Install Git before you set up Python.
The Python installer fetches [matter-physics](https://github.com/SlyDucc/matter-physics) at the commit in `pyproject.toml`.
That package contains the material catalog, JAX physics, and optional CUDA kernels.
This repository contains the agents, training code, and viewer.

### Python

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e '.[dev]'           # CPU
uv pip install --python .venv/bin/python -e '.[dev,cuda]'      # NVIDIA GPU instead (Linux)
```

Without `uv`, use plain `pip`: `python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'`.
The commands assume Linux or WSL and the `.venv/bin/` folder.
macOS works for the CPU install. The NVIDIA install has no macOS test yet.

To try a development checkout, install it after the project with
`uv pip install --python .venv/bin/python --no-deps -e ../matter-physics`.
Run `uv sync --locked --extra dev` to restore the pinned CPU environment.
Add `--extra cuda` to restore the GPU environment. Rebuild the CUDA library after changing native sources.

### CUDA physics

JAX is the default physics engine and the reference for the optional CUDA kernels.
You can choose movement, structural support, contact reactions, heat, fire, and charge separately.
JAX supplies the random draws and runs the other passes.

CUDA searches for downhill paths and chooses cell swaps. JAX applies the swaps.
When a horizontal plane has more than 1,024 cells (`X × Z`), JAX searches for paths and CUDA chooses swaps.
JAX handles support when the grid has more than 32 rows along the Y axis.

Install the NVIDIA GPU Python dependencies first.
The build needs CMake 3.24 or later, a C++20 compiler, and the CUDA Toolkit with `nvcc`.
The project tested this build with CUDA Toolkit 12.9.

From the repository root, build the library from the installed `matter_physics` package.
The tests compare individual passes and complete ticks with JAX on the same GPU.

```bash
physics=$(.venv/bin/python -c 'import matter_physics; print(matter_physics.__path__[0])')
cmake --fresh -S "$physics" -B build/physics \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python" -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_BUILD_TYPE=Release
cmake --build build/physics
ENN_CUDA_LIBRARY="$PWD/build/physics/libenn_physics.so" JAX_PLATFORMS=cuda \
  .venv/bin/python -m pytest tests/python/matter/test_cuda_*.py
```

Use `--cuda` to run all available kernels. Add `--cuda-passes react` to choose only contact reactions.
With `--compare`, the profiler checks the output against JAX and alternates the timing order.
The profiler times each pass separately and measures complete scheduled ticks without agents.
Gate 5 measures full generations with agents. With `--compare`, it checks fitness before each population update.

```bash
JAX_PLATFORMS=cuda .venv/bin/python experiments/gates/profile_physics.py
JAX_PLATFORMS=cuda .venv/bin/python experiments/gates/profile_physics.py --compare --cuda build/physics/libenn_physics.so
JAX_PLATFORMS=cuda .venv/bin/python experiments/gates/gate5_speed.py
JAX_PLATFORMS=cuda .venv/bin/python experiments/gates/gate5_speed.py --compare --cuda build/physics/libenn_physics.so
```

## Run the 3D physics sandbox

Start the physics sandbox viewer in your browser:

```bash
.venv/bin/python -m evolutionary_neural_networks.viewer.matter --sandbox --port 8091
```

Port `8080` is the viewer default port, so benchmarks and tests use port 0 or at least 8090 to avoid colliding with a running viewer.
Use `--port 8091` or a higher free port instead.
Add `--cpu` to force JAX onto the CPU.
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
See [Training controls](docs/reference/http-apis.md#training-controls) for details about playback.

Run a short CPU smoke check of stage 1 evolution:

```bash
JAX_PLATFORMS=cpu .venv/bin/python experiments/evolve/stage1.py --smoke
```

The stage runners are `experiments/evolve/stage1.py`, `experiments/evolve/stage2.py`, `experiments/evolve/stage3.py`, `experiments/evolve/stage4.py`, `experiments/evolve/stage4_stepup.py`, and `experiments/evolve/comm.py`.
Each runner writes `summary.json` and `history.jsonl` into its output directory.
It saves the best genome, final champion, and full population in separate files.
See [Continue evolution](docs/how-to/run-matter-evolution-stages.md#continue-evolution) to use a saved population.
The default output directory for stage 1 is `runs/stage1/`, which Git ignores.

Run the gate 5 speed benchmark over full evolution generations:

```bash
.venv/bin/python experiments/gates/gate5_speed.py
```

## Run the checks

Run the Python tests and the linters before you open a pull request:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 3 --dist loadgroup
.venv/bin/ruff format --check . && .venv/bin/ruff check .
.venv/bin/python scripts/check_code_size.py --require-empty
JAX_PLATFORMS=cpu .venv/bin/python scripts/gen_project_reference.py --check
JAX_PLATFORMS=cpu .venv/bin/python scripts/gen_config_reference.py --check
vale README.md AGENTS.md CONTRIBUTING.md docs
```

The default test suite runs on the CPU only, because bit-exact tests fail on a GPU.
The `vale` command needs [Vale](https://vale.sh/docs/install) and only matters for documentation edits.

## Documentation

Start at the [documentation hub](docs/index.md).
Read the [getting started tutorial](docs/tutorials/getting-started.md) for your first run.
Browse the [architecture decisions](docs/adr/) or read the [ADR lifecycle guide](docs/adr/index.md).

## License

This project uses the MIT license. Read the [LICENSE](LICENSE) file.
