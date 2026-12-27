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
Sim applies physical commands, advances the world and returns the current state.
This repository supplies the material catalog, JAX bindings, sensors, brains, training code and viewer.

### Python

```bash
uv sync --locked --python 3.12 --extra dev
```

For a CPU install with `pip`, run `python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'`.
The commands assume Linux or WSL and the `.venv/bin/` folder.

The installer builds the CPU library. Each brain receives the same observation fields and returns an action vector.
The training loop keeps brain memory, chooses physical commands and computes feedback.

For any policy, use the [environment calls](src/evolutionary_neural_networks/matter/world/environment.py).
Call `reset` to get a frame. Read its fields directly or use `observe` for the sensors in this repository.
Pass `Actions(motion, interaction, signal)` to `step` to get the next frame.
Both frames contain only cells, bodies, the random key, tick and step.
For example, `frame.bodies.energy` gives each body's current reserve.

The [install check](scripts/check_sim_install.py) shows a two-agent policy with no learned parameters.
See [Sim's native interface](https://github.com/SlyDucc/sim/blob/main/docs/reference/agent-interface.md)
for shapes, action indices and a link to the C++ and CUDA headers.

For an NVIDIA GPU, follow [CUDA physics](#cuda-physics).
The [replay tests](tests/sim) check the state, the actions, and the sensors.
They compare a full native step with separate action, physics, and body updates.
Run the same world alone and in a batch to check that other worlds cannot change its state.

By default, Sim rounds the product to `float32` before addition on both devices.
To replay a CPU run that used fused arithmetic, set `SIM_CPU_ROUNDING=fused` before starting Python.
The [replay record](docs/how-to/run-matter-evolution-stages.md#read-the-result-files) gives the checkpoint setting.

To use a local Sim checkout, add these options to the install command.
Replace `/path/to/sim` with the full path to the checkout.

```text
--reinstall-package evolutionary-neural-networks -C cmake.define.FETCHCONTENT_SOURCE_DIR_SIM=/path/to/sim
```

Run the install command with `--reinstall-package evolutionary-neural-networks` to restore the pinned revision.

### CUDA physics

On Linux, install the CUDA Toolkit with `nvcc`. The project tested this build with CUDA Toolkit 12.9.
If `nvcc` is outside `PATH`, set `CUDACXX` to its full path.
Build the CPU and CUDA code together for the local GPU.

```bash
uv sync --locked --python 3.12 --extra dev --extra cuda --reinstall-package evolutionary-neural-networks \
  -C cmake.define.SIM_ENABLE_CUDA=ON -C cmake.define.CMAKE_CUDA_ARCHITECTURES=native
export JAX_PLATFORMS=cuda
```

Training and the viewer use the installed library.
Use its path to test individual CUDA passes and complete rollouts on the same GPU.

```bash
lookup='from importlib.util import find_spec; print(find_spec("sim.libenn_physics").origin)'
export ENN_CUDA_LIBRARY=$(.venv/bin/python -c "$lookup")
.venv/bin/python -m pytest tests/python/matter/test_cuda_*.py
.venv/bin/python -m pytest tests/sim
```

### Measure native performance

Run a native benchmark with the installed library. Each sample starts from the same inputs.
The benchmark checks the complete outputs against a warmup run and records the timing samples.

```bash
JAX_PLATFORMS=cuda .venv/bin/python experiments/benchmarks/sim_physics.py \
  --scope generation --steps 4000 --reps 7 --out experiments/results/sim/generation.json
```

Use `--architecture` with `--scope generation` or with `experiments/gates/gate5_speed.py`.
Choose `growing` (the default), `gru`, `gru_memory`, `lstm`, or `transformer`.
The native benchmark repeats one generation on the same worlds and genomes.
It reports the bytes per genome, the bytes of brain state per agent, and the rates at the median generation time.

Gate 5 passes the new population to the next generation.
After one warmup generation, it starts the timer before the key split and stops when the new population is ready.
The rates use the median time for a complete generation. The projection uses the mean.

Gate 5 reports the time to compile the evaluation and evolution functions separately from the warmup.
`temporary_bytes` gives the compiler estimate for each function. `peak_bytes` is the peak device allocation
since the start of the process, including setup. This field is null if the device does not report it.

### Compare with JAX

Use the historical implementation to investigate changes. The physical rules take priority when an old result is wrong.
For example, the old movement rule let parcels cross a solid corner.
The [movement tests](tests/python/matter/physics/test_cells_move_fields.py) track each parcel along an open route.
The [pressure tests](tests/sim/test_flow.py) check that batching does not change a solve.

Run these native checks from a source archive or a shallow clone without the old commit.

```bash
.venv/bin/python -m pytest tests/sim/test_flow.py tests/sim/test_shared_flow.py tests/sim/test_agent_io.py
```

The tests for unchanged operations and the cost checks read the original JAX physics from a fixed Git commit.
For a shallow clone, fetch that commit first. To run a comparison outside pytest, extract the same package.

```bash
revision=004bdd89464abc8d7075b94648782acbbae68279
git cat-file -e "$revision" || git fetch --depth=1 origin "$revision"
export SIM_REFERENCE="$(mktemp -d)"
git archive "$revision:src/evolutionary_neural_networks/matter" | tar -x -C "$SIM_REFERENCE"
```

Use a trusted checkout because Python runs code from `SIM_REFERENCE`.
Set `SIM_BACKEND=jax` before starting Python to run the reference.
The channel projection experiment uses this checkout to prepare the input velocities.
The step speed benchmark uses it for the optional JAX support timing.

For a historical comparison, add `--compare-jax` to the [benchmark command](#measure-native-performance).
The benchmark times both versions only when the results match.
When they differ, the report records the first difference and gives native timings alone.

The [agent replay](tests/sim/test_agent_io.py) fixes GPU autotuning on both sides of its byte comparison.
With timing-based autotuning, the compiler can choose different kernels for the same brain calculation.
The benchmark and training keep the usual compiler settings.

The physics profiler and Gate 5 benchmark accept the library path with `--cuda`.
Use `--cuda` for the full Sim schedule. Add `--cuda-passes react` to run only contact reactions in CUDA.

With `--compare`, the profiler checks the output against JAX and alternates the timing order.
The profiler times each pass separately and measures complete scheduled ticks without agents.
Gate 5 measures full generations with agents. With `--compare`, it checks that the fitness values are finite
and equal before each population update.
Each comparison sample adds the same preparation and evolution times to one evaluation time.
The timer excludes the fitness check.

```bash
SIM_BACKEND=jax JAX_PLATFORMS=cuda .venv/bin/python experiments/gates/profile_physics.py
JAX_PLATFORMS=cuda .venv/bin/python experiments/gates/profile_physics.py --compare --cuda "$ENN_CUDA_LIBRARY"
SIM_BACKEND=jax JAX_PLATFORMS=cuda .venv/bin/python experiments/gates/gate5_speed.py
JAX_PLATFORMS=cuda .venv/bin/python experiments/gates/gate5_speed.py --compare --cuda "$ENN_CUDA_LIBRARY"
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
