"""Check that the physics profiler measures a batch and replays the scheduler's pass keys and phases."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.step import run_ticks

SCRIPT = Path(__file__).resolve().parents[3] / "experiments/gates/profile_physics.py"


def test_slow_pass_replays_scheduler():
    isolated_pass = runpy.run_path(str(SCRIPT))["_isolated_pass"]
    key = jax.random.PRNGKey(7)
    cells = Cells(*(jnp.zeros(8, jnp.uint32) for _ in range(8)))

    def identity(current, chem, subkey, phase):
        return current

    def record(current, chem, subkey, phase):
        return current.replace(age=current.age.at[phase].add(subkey[0]))

    scheduled = run_ticks(cells, None, key, 0, 16, passes=(identity, record), rates=(1, 2))
    isolated = isolated_pass(record, None, 1, 2, 8)(cells, key)
    np.testing.assert_array_equal(isolated.age, scheduled.age)


def test_batched_timing_omits_compile_and_warmup(monkeypatch):
    measure = runpy.run_path(str(SCRIPT))["_measure"]
    clock = iter([0, 10, 10, 11, 11, 14, 14, 16])
    monkeypatch.setitem(measure.__globals__, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    result = measure(lambda x: x + 1, (jnp.zeros(2),), calls=8, reps=3)
    assert result["compile_s"] == 10
    assert result["samples_ms"] == [125, 375, 250]
    assert result["median_ms"] == 250
