#!/usr/bin/env bash
# Set up the packed code on a remote GPU box: uv, a Python 3.12 venv, pinned GPU dependencies, and patched JaxLife.
# Usage (inside the unpacked repo/ folder): scripts/setup_remote.sh
# Needs internet access (PyPI, github.com) and an NVIDIA driver that supports CUDA 12.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
jaxlife_commit=28d97fe

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

[[ -x .venv/bin/python ]] || uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-gpu.txt
uv pip install --python .venv/bin/python -e '.[dev]'

if [[ ! -d vendor/jaxlife ]]; then
    git clone https://github.com/luchris429/jaxlife vendor/jaxlife
    git -C vendor/jaxlife checkout -q "$jaxlife_commit"
    for p in patches/jaxlife-*.patch; do
        git -C vendor/jaxlife apply "../../$p"
    done
fi
scripts/link_jaxlife.sh

.venv/bin/python -c 'import jax, world.world; print("jax", jax.__version__, "devices:", jax.devices())'
