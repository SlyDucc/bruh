#!/usr/bin/env bash
# Set up the packed code on a remote GPU box: uv, a Python 3.12 venv, and pinned GPU dependencies.
# Usage (inside the unpacked repo/ folder): scripts/remote/setup.sh
# Needs internet access (PyPI, github.com) and an NVIDIA driver that supports CUDA 12.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

[[ -x .venv/bin/python ]] || uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-gpu.txt
uv pip install --python .venv/bin/python -e '.[dev,cuda]'

.venv/bin/python -c 'import jax; from evolutionary_neural_networks.matter.world import step_world; print("jax", jax.__version__, "devices:", jax.devices())'
