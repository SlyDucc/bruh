"""Choose the JAX device for the viewer and configure its compile cache.

Stdlib-only on purpose: nothing here may import jax or numpy, so selection
can run (and be tested) before JAX is imported and without a GPU present.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
from collections.abc import Callable, Mapping, MutableMapping

GPU_FREE_MAX_USED_MB = 1500
GPU_FREE_MIN_FREE_MB = 3000
GPU_FREE_MAX_UTIL = 20
SANDBOX_MEM_FRACTION = "0.20"

_MEM_FRACTION_ENV = "XLA_PYTHON_CLIENT_MEM_FRACTION"


def probe_gpu_status() -> dict | None:
    """Return one GPU's status from `nvidia-smi`, or None if unavailable."""
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return None
    try:
        result = subprocess.run(
            [
                binary,
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    line = result.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != 4:
        return None
    try:
        return {
            "name": parts[0],
            "memory_used_mb": int(parts[1]),
            "memory_total_mb": int(parts[2]),
            "utilization": int(parts[3]),
        }
    except ValueError:
        return None


def is_gpu_free(status: dict | None) -> bool:
    """True iff `status` shows a GPU idle enough to self-select."""
    if status is None:
        return False
    try:
        used = int(status["memory_used_mb"])
        total = int(status["memory_total_mb"])
        util = int(status["utilization"])
    except (KeyError, TypeError, ValueError):
        return False
    return used <= GPU_FREE_MAX_USED_MB and (total - used) >= GPU_FREE_MIN_FREE_MB and util <= GPU_FREE_MAX_UTIL


def _mem_fraction_update(env: Mapping[str, str]) -> dict[str, str]:
    if _MEM_FRACTION_ENV in env:
        return {}
    return {_MEM_FRACTION_ENV: SANDBOX_MEM_FRACTION}


def _device_from_jax_platforms(value: str) -> str:
    first = value.split(",")[0].strip().lower()
    if first in ("gpu", "cuda", "rocm"):
        return "gpu"
    return first or "cpu"


def select_viewer_device(
    *,
    sandbox: bool,
    gpu: bool,
    cpu: bool,
    env: Mapping[str, str],
    probe: Callable[[], dict | None] = probe_gpu_status,
) -> tuple[str, str, dict[str, str]]:
    """Pick ("cpu"|"gpu", reason, env updates to apply before importing jax)."""
    if gpu and cpu:
        raise ValueError("--gpu and --cpu are mutually exclusive")
    if cpu:
        return "cpu", "--cpu flag", {"JAX_PLATFORMS": "cpu"}
    if gpu:
        return "gpu", "--gpu flag", _mem_fraction_update(env)
    platforms = env.get("JAX_PLATFORMS", "")
    if platforms:
        return _device_from_jax_platforms(platforms), "JAX_PLATFORMS env", {}
    if not sandbox:
        return "cpu", "default (pass --gpu to opt in)", {"JAX_PLATFORMS": "cpu"}
    try:
        status = probe()
    except Exception:
        status = None
    if is_gpu_free(status):
        return "gpu", "sandbox auto: GPU free", _mem_fraction_update(env)
    return "cpu", "sandbox auto: GPU busy or unavailable", {"JAX_PLATFORMS": "cpu"}


def _default_cache_dir(default_dir: pathlib.Path | None) -> pathlib.Path:
    if default_dir is not None:
        return default_dir
    try:
        root = pathlib.Path(__file__).resolve().parents[3]
    except (IndexError, OSError, RuntimeError):
        return pathlib.Path.home() / ".cache" / "enn-jax"
    if not ((root / "src" / "evolutionary_neural_networks").exists() or (root / "pyproject.toml").exists()):
        return pathlib.Path.home() / ".cache" / "enn-jax"
    return root / ".cache" / "jax"


def configure_jax_cache(env: MutableMapping[str, str], default_dir: pathlib.Path | None = None) -> pathlib.Path | None:
    """Set persistent JAX compile-cache defaults in `env`; None opts out."""
    if env.get("ENN_NO_JAX_CACHE") == "1":
        return None
    env.setdefault("JAX_COMPILATION_CACHE_DIR", str(_default_cache_dir(default_dir)))
    env.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    env.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
    return pathlib.Path(env["JAX_COMPILATION_CACHE_DIR"])


__all__ = [
    "GPU_FREE_MAX_USED_MB",
    "GPU_FREE_MAX_UTIL",
    "GPU_FREE_MIN_FREE_MB",
    "SANDBOX_MEM_FRACTION",
    "configure_jax_cache",
    "is_gpu_free",
    "probe_gpu_status",
    "select_viewer_device",
]
