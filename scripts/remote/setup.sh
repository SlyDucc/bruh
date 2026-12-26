#!/usr/bin/env bash
# Set up the packed code on a remote GPU box: uv, a Python 3.12 venv, and pinned GPU dependencies.
# Usage (inside the unpacked repo/ folder): scripts/remote/setup.sh
# Needs Git, CMake, C17 and C++20 compilers, a CUDA 12 driver, and access to PyPI and GitHub.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

[[ -x .venv/bin/python ]] || uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-gpu.txt
build=()
if command -v nvcc >/dev/null || [[ -n "${CUDACXX:-}" ]]; then
    build=(--reinstall-package matter-physics
        --config-settings-package matter-physics:cmake.define.SIM_ENABLE_CUDA=ON
        --config-settings-package matter-physics:cmake.define.CMAKE_CUDA_ARCHITECTURES=native)
fi
uv pip install --python .venv/bin/python "${build[@]}" -e '.[dev,cuda]'

.venv/bin/python - <<'PY'
import jax
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.step import run_tick

chem = compile_catalog()
cells = initial_cells(Config(8, 8, 8), chem)
key = jax.random.key(7)
tick = jax.jit(lambda c, k: run_tick(c, chem, k, 0)).lower(cells, key)
jax.block_until_ready(tick.compile()(cells, key))
engine = "Sim" if "sim_ticks" in tick.as_text() else "JAX"
print("jax", jax.__version__, "devices:", jax.devices(), "physics:", engine)
PY
