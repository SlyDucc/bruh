"""Check that the physics profiler measures a batch and replays the scheduler's pass keys and phases."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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


def test_compare_requires_cuda_backend():
    parse = runpy.run_path(str(SCRIPT))["parse_args"]
    with pytest.raises(SystemExit):
        parse(["--compare"])
    assert parse(["--compare", "--cuda-move", "lib.so"]).cuda_passes == ("move",)
    assert parse(["--cuda", "lib.so", "--cuda-passes", "heat", "--compare"]).cuda_passes == ("heat",)


def test_compare_alternates_paired_measurements(monkeypatch):
    measure = runpy.run_path(str(SCRIPT))["_measure"]
    # Two compilations, then candidate/reference and reference/candidate.
    clock = iter([0, 10, 10, 30, 30, 31, 31, 35, 35, 43, 43, 46])
    monkeypatch.setitem(measure.__globals__, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    cells = Cells(*(jnp.zeros(2, jnp.uint8) for _ in range(8)))
    result = measure(lambda c: c, (cells,), calls=8, reps=2, reference=lambda c: c)
    assert result["compile_s"] == 10
    assert result["reference"]["compile_s"] == 20
    assert result["samples_ms"] == [125, 375]
    assert result["reference"]["samples_ms"] == [500, 1000]
    assert result["speedup"] == 3
    assert result["parity"] is True
    assert result["mismatched_fields"] == []


def test_compare_detects_signed_zero_and_missing_payload():
    measure = runpy.run_path(str(SCRIPT))["_measure"]
    cells = Cells(*(jnp.zeros(2) for _ in range(8)))

    def candidate(c):
        return c.replace(temp=-c.temp, moisture=c.age)

    result = measure(candidate, (cells,), calls=1, reps=1, reference=lambda c: c)
    assert result["parity"] is False
    assert result["mismatched_fields"] == ["temp", "moisture"]


def test_compare_saves_report_and_fails_on_mismatch(monkeypatch, tmp_path):
    main = runpy.run_path(str(SCRIPT))["main"]
    monkeypatch.setitem(main.__globals__, "profile", lambda args: {"parity": False})
    path = tmp_path / "report.json"
    with pytest.raises(SystemExit, match="differed from JAX"):
        main(["--compare", "--cuda", "lib.so", "--out", str(path)])
    assert '"parity": false' in path.read_text()
