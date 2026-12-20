"""Shared JAX compile cache and CPU XLA fast-compile setup for Python tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / ".cache" / "jax-tests"
DEFAULT_CACHE_CAP_BYTES = 2 * 1024**3
# JAX rescans the whole cache directory under one file lock on every write, so each cached entry slows every
# later write on every worker. Eager ops compile in well under this time and recompiling them costs less than
# caching them: an empty-cache run with a 0 s floor writes about 4,300 entries and takes about 2.5 times as long.
MIN_CACHED_COMPILE_SECS = 0.25


def worker_id() -> str:
    """Return the pytest-xdist worker id (``gw0``, ``gw1``, ...), or empty outside xdist."""
    return os.environ.get("PYTEST_XDIST_WORKER", "")


def env_enabled(name: str) -> bool:
    """Return True unless an environment switch variable disables a feature."""
    return os.environ.get(name, "1").strip().lower() not in {"0", "false", "no", "off", ""}


def cache_cap_bytes() -> int:
    """Return the byte cap for the persistent test compile cache."""
    try:
        value = int(os.environ.get("ENN_TEST_JAX_CACHE_MAX_BYTES", ""))
    except ValueError:
        return DEFAULT_CACHE_CAP_BYTES
    return value if value > 0 else DEFAULT_CACHE_CAP_BYTES


def prune_jax_cache(cap: int | None = None) -> None:
    """Delete oldest cache files until the cache fits its cap; controller only, workers skip."""
    if worker_id():
        return
    limit = cache_cap_bytes() if cap is None else cap
    try:
        files = [path for path in CACHE_DIR.rglob("*") if path.is_file()]
    except OSError:
        return
    entries: list[tuple[float, int, Path]] = []
    for path in files:
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((stat.st_mtime, stat.st_size, path))
    excess = sum(size for _, size, _ in entries) - limit
    for _, size, path in sorted(entries):
        if excess <= 0:
            break
        try:
            path.unlink()
        except OSError:
            continue
        excess -= size


def setup_xla_fast_compile() -> None:
    """Append test-only XLA -O0 flags for fast CPU compiles unless disabled; runs before jax import."""
    if "--runslow" in sys.argv or not env_enabled("ENN_TEST_XLA_FAST"):
        return
    if os.environ.get("JAX_PLATFORMS", "cpu").strip().lower() != "cpu":
        return
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_backend_optimization_level" in flags:
        return
    fast = "--xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true"
    os.environ["XLA_FLAGS"] = f"{flags} {fast}".strip()


def setup_jax_cache() -> None:
    """Point JAX at the shared persistent compile cache unless it is disabled by env."""
    if not env_enabled("ENN_TEST_JAX_CACHE"):
        return
    try:
        import jax
    except ImportError:
        return
    try:
        import filelock  # noqa: F401
    except ImportError:
        if worker_id():
            raise RuntimeError("filelock required for shared JAX cache under xdist: pip install -e .[dev]") from None
        print("warning: filelock missing; compile cache runs unlocked, pip install -e .[dev]")
        filelock = None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prune_jax_cache()
    jax.config.update("jax_compilation_cache_dir", str(CACHE_DIR))
    if filelock is not None:
        jax.config.update("jax_compilation_cache_max_size", cache_cap_bytes())
    jax.config.update("jax_persistent_cache_min_compile_time_secs", MIN_CACHED_COMPILE_SECS)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


def setup_jax_environment() -> None:
    """Configure CPU default platform, XLA fast compile flags, and shared JAX cache."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    setup_xla_fast_compile()
    setup_jax_cache()
