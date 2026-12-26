#!/usr/bin/env bash
# Set up the packed code on a remote GPU box: uv, a Python 3.12 venv, and pinned GPU dependencies.
# Usage (inside the unpacked repo/ folder): scripts/remote/setup.sh
# Needs Git, CMake, a C++20 compiler, the CUDA 12 toolkit and driver, and access to PyPI and GitHub.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

if ! command -v "${CUDACXX:-nvcc}" >/dev/null; then
    echo "Sim needs the CUDA toolkit. Add nvcc to PATH or set CUDACXX to its full path." >&2
    exit 1
fi

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

[[ -x .venv/bin/python ]] || uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-gpu.txt
uv pip install --python .venv/bin/python --reinstall-package evolutionary-neural-networks \
    -C cmake.define.SIM_ENABLE_CUDA=ON \
    -C cmake.define.CMAKE_CUDA_ARCHITECTURES=native -e '.[dev,cuda]'

JAX_PLATFORMS=cuda .venv/bin/python scripts/check_sim_install.py
