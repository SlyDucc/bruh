"""Choose the JAX device for the viewer and configure its compile cache.

Stdlib-only on purpose: nothing here may import jax or numpy, so selection
can run (and be tested) before JAX is imported and without a GPU present.
"""

from __future__ import annotations

import logging
import os
import pathlib
import shutil
import subprocess
from collections.abc import Callable, Mapping, MutableMapping

logger = logging.getLogger(__name__)

GPU_FREE_MIN_FREE_MB = 3000
GPU_FREE_MARGIN_MB = 1024
GPU_FREE_MAX_UTIL = 20
SANDBOX_MEM_FRACTION = "0.20"

_MEM_FRACTION_ENV = "XLA_PYTHON_CLIENT_MEM_FRACTION"
_GPU_MEM_FRACTION = 0.20
_SMI_TIMEOUT_S = 5


def _visible_gpu_ids(env: Mapping[str, str]) -> list[str] | None:
    """Return the `CUDA_VISIBLE_DEVICES` ids, or None when the variable is unset (all GPUs visible)."""
    if "CUDA_VISIBLE_DEVICES" not in env:
        return None
    return [item.strip() for item in env["CUDA_VISIBLE_DEVICES"].split(",") if item.strip() and item.strip() != "-1"]


def _parse_gpu_rows(stdout: str) -> list[dict]:
    """Parse `nvidia-smi` CSV rows into status dicts, skipping malformed lines."""
    rows = []
    for line in stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            rows.append(
                {
                    "name": parts[0],
                    "memory_used_mb": int(parts[1]),
                    "memory_total_mb": int(parts[2]),
                    "utilization": int(parts[3]),
                }
            )
        except ValueError:
            continue
    return rows


def _worst_gpu_status(rows: list[dict]) -> dict:
    """Summarise several GPUs by their least free memory and highest utilization."""
    representative = dict(min(rows, key=lambda row: row["memory_total_mb"] - row["memory_used_mb"]))
    representative["utilization"] = max(row["utilization"] for row in rows)
    return representative


def probe_gpu_status(env: Mapping[str, str] | None = None) -> dict | None:
    """Return the worst visible GPU's status from `nvidia-smi`, or None if unavailable or none are visible.

    Honours `CUDA_VISIBLE_DEVICES`: an empty value means no GPU is visible, and
    listed ids restrict the query to exactly the GPUs JAX would see.
    """
    visible = _visible_gpu_ids(os.environ if env is None else env)
    if visible is not None and not visible:
        return None
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return None
    cmd = [binary, "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]
    if visible:
        cmd += ["-i", ",".join(visible)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=_SMI_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    rows = _parse_gpu_rows(result.stdout)
    return _worst_gpu_status(rows) if rows else None


def is_gpu_free(status: dict | None) -> bool:
    """True iff `status` shows a GPU idle enough to self-select: low utilization and enough free memory.

    Free memory must cover both the 3000 MB floor and the 0.20 JAX memory
    fraction of the card plus a 1024 MB margin, so another job holding memory
    does not by itself push the viewer to the CPU.
    """
    if status is None:
        return False
    try:
        used = int(status["memory_used_mb"])
        total = int(status["memory_total_mb"])
        util = int(status["utilization"])
    except (KeyError, TypeError, ValueError):
        return False
    required_free = max(GPU_FREE_MIN_FREE_MB, int(_GPU_MEM_FRACTION * total) + GPU_FREE_MARGIN_MB)
    return (total - used) >= required_free and util <= GPU_FREE_MAX_UTIL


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
        chosen = _device_from_jax_platforms(platforms)
        return chosen, "JAX_PLATFORMS env", _mem_fraction_update(env) if chosen == "gpu" else {}
    if not sandbox:
        return "cpu", "default (pass --gpu to opt in)", {"JAX_PLATFORMS": "cpu"}
    try:
        status = probe()
    except Exception:
        # A missing GPU or `nvidia-smi` makes the probe return None, so a raise here is a real fault.
        logger.warning("GPU probe failed; the sandbox viewer falls back to the CPU", exc_info=True)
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
    "GPU_FREE_MARGIN_MB",
    "GPU_FREE_MAX_UTIL",
    "GPU_FREE_MIN_FREE_MB",
    "SANDBOX_MEM_FRACTION",
    "configure_jax_cache",
    "is_gpu_free",
    "probe_gpu_status",
    "select_viewer_device",
]
