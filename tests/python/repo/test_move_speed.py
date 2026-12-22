"""Check the movement benchmark report on a tiny CPU replay with known block counts."""

import json
import os
import subprocess
import sys
from pathlib import Path

from _pytest_plugins.jax_cache import CACHE_DIR, env_enabled


def test_movement_report():
    """Exercise zero activity, exact capacity and fallback in one eight-phase cycle."""
    script = Path(__file__).resolve().parents[3] / "experiments/benchmarks/move_speed.py"
    args = "--grid 4 4 4 --worlds 1 --ticks 8 --scene dense --capacity 2 --compare-idle"
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    if env_enabled("ENN_TEST_JAX_CACHE"):
        env["JAX_COMPILATION_CACHE_DIR"] = str(CACHE_DIR)
    result = subprocess.run(
        [sys.executable, str(script), *args.split()],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    # The shell leaves a 2x2x2 interior. With one, two or three shifted axes,
    # its gas occupies four, two or one active blocks respectively.
    assert report["blocks"] == 8
    assert report["matched_ticks"] == 8
    assert report["idle_ticks"] == 1
    assert report["mean_active_blocks"] == (3 * 4 + 3 * 2 + 1) / 8
    assert report["max_active_blocks"] == 4
    assert report["p95_capacity_ratio"] == 2
    assert report["full"]["fallback_ticks"] == 0
    assert report["sparse"]["fallback_ticks"] == report["early_exit"]["fallback_ticks"] == 3
