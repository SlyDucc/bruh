"""Zero-recompile, bit-for-bit parity, and control-validation tests for the live sandbox."""

import random

import numpy as np
import pytest
from sandbox_perf_helpers import (
    MIXED_KINDS,
    SMALL,
    _assert_bodies_equal,
    _assert_cells_equal,
    _assert_status_contract,
    _compile_count,
    _expected_device,
    _make_sim,
    _manual_reference,
    _reset,
    _soil_id,
    _spawn,
)

from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES
from evolutionary_neural_networks.viewer import sandbox_sim as sandbox_sim_module


@pytest.fixture(scope="module")
def sim8():
    """One shared 8x8x8 sim for the direct recompile tests; each test resets it.

    Sharing pays each per-instance JAX compile once and keeps the fast suite
    inside its ~10 s budget when implemented. The sim is never started, so
    `step_once`/`control` run synchronously on the test thread.
    """
    sim = _make_sim(SMALL)
    yield sim


def _warm_and_count(sim, warm_steps: int = 2) -> int:
    _compile_count(sim)  # fail fast on a pre-contract tree, before paying compile time
    for _ in range(warm_steps):
        sim.step_once()
    return _compile_count(sim)


def _assert_zero_recompiles(sim, measured_steps: int, between=None, count_before: int | None = None) -> None:
    before = _compile_count(sim) if count_before is None else count_before
    for index in range(measured_steps):
        if between is not None:
            between(index)
        sim.step_once()
    delta = _compile_count(sim) - before
    assert delta == 0, f"expected 0 recompiles over {measured_steps} measured steps, got delta={delta}"


def test_zero_recompiles_0_agents_50_steps(sim8) -> None:
    _reset(sim8)
    assert _compile_count(sim8) >= 0
    before = _warm_and_count(sim8)
    _assert_zero_recompiles(sim8, 50, count_before=before)
    _assert_status_contract(sim8.status())
    assert sim8.info().get("device") == _expected_device()


def test_zero_recompiles_8_homogeneous_agents_50_steps(sim8) -> None:
    _reset(sim8)
    _spawn(sim8, ["reactive"] * 8, SMALL, random.Random(101))
    before = _warm_and_count(sim8)
    _assert_zero_recompiles(sim8, 50, count_before=before)


def test_zero_recompiles_8_mixed_agents_50_steps(sim8) -> None:
    _reset(sim8)
    _spawn(sim8, list(MIXED_KINDS), SMALL, random.Random(202))
    before = _warm_and_count(sim8)
    _assert_zero_recompiles(sim8, 50, count_before=before)


def test_zero_recompiles_with_interleaved_live_edits_50_steps(sim8) -> None:
    _reset(sim8)
    rng = random.Random(303)
    _spawn(sim8, ["reactive"] * 4, SMALL, rng)
    soil = _soil_id(sim8)
    before = _warm_and_count(sim8)

    def edit_every_tenth(index: int) -> None:
        if index % 10 == 9:
            x, y, z = rng.randrange(1, SMALL[0] - 1), SMALL[1] - 2, rng.randrange(1, SMALL[2] - 1)
            sim8.control({"action": "edit", "edit": {"op": "paint", "x": x, "y": y, "z": z, "material": soil}})

    _assert_zero_recompiles(sim8, 50, between=edit_every_tenth, count_before=before)


def test_zero_recompiles_across_manual_tick_counts(sim8) -> None:
    _reset(sim8)
    sim8.control({"action": "set", "physics_ticks": 1})
    before = _warm_and_count(sim8)
    for ticks in (1, 4, 16, 7):
        body = sim8.control({"action": "set", "physics_ticks": ticks})
        assert body.get("physics_ticks") == ticks, (
            f"set physics_ticks={ticks} not reflected: {body.get('physics_ticks')!r}"
        )
        _assert_zero_recompiles(sim8, 3, count_before=_compile_count(sim8))
    assert _compile_count(sim8) == before, "changing physics_ticks must not recompile the physics JIT"


def test_zero_agent_fast_path_matches_full_path_bit_for_bit() -> None:
    """0-agent steps match a `run_ticks`-only reference on cells, bodies, and rng key.

    Uses `preset=None` so the default pass-rates contract (brief 273 section
    1.2 item 1) is exercised too: rates must be `DEFAULT_PASS_RATES`.
    """
    sim = _make_sim(SMALL, preset=None, num_agents=8)
    try:
        status = sim.status()
        assert status.get("pass_rates") == list(DEFAULT_PASS_RATES), (
            f"preset=None must default pass_rates to DEFAULT_PASS_RATES, got {status.get('pass_rates')!r}"
        )
        assert [bool(v) for v in status.get("pass_enabled", [])] == [True] * len(DEFAULT_PASS_RATES)
        _assert_status_contract(status)
        bodies_before = sim._bodies
        expected_cells, expected_key, expected_tick = _manual_reference(sim, steps=3)
        before = _warm_and_count(sim, warm_steps=0)
        for _ in range(3):
            sim.step_once()
        _assert_cells_equal(expected_cells, sim._cells)
        _assert_bodies_equal(bodies_before, sim._bodies)
        np.testing.assert_array_equal(np.asarray(expected_key), np.asarray(sim._rng_key))
        assert sim.status()["tick"] == expected_tick
        assert _compile_count(sim) - before >= 0  # field exists; delta pinned by recompile tests
    finally:
        if hasattr(sim, "stop"):
            try:
                sim.stop(timeout=1)
            except Exception:
                pass


def test_single_tick_loop_matches_run_ticks_bit_for_bit(sim8) -> None:
    """Stepping at `physics_ticks=4` matches `run_ticks(..., 4)` bit-for-bit.

    The reference is computed eagerly with `run_ticks` from the warmed state;
    the sim reaches the same state through its single-tick JIT loop.
    """
    _reset(sim8)
    sim8.control({"action": "set", "physics_ticks": 4})
    sim8.step_once()  # warm-up compiles; parity is measured from this state
    bodies_before = sim8._bodies
    expected_cells, expected_key, expected_tick = _manual_reference(sim8, steps=2)
    before = _compile_count(sim8)
    for _ in range(2):
        sim8.step_once()
    _assert_cells_equal(expected_cells, sim8._cells)
    _assert_bodies_equal(bodies_before, sim8._bodies)
    np.testing.assert_array_equal(np.asarray(expected_key), np.asarray(sim8._rng_key))
    status = sim8.status()
    assert status["tick"] == expected_tick and status["physics_ticks"] == 4
    assert _compile_count(sim8) == before, "single-tick loop must not recompile across steps"


def test_set_physics_ticks_control_and_validation(sim8) -> None:
    """`set` accepts physics_ticks 1..16, reflects it in status, and rejects bad values."""
    max_ticks = getattr(sandbox_sim_module, "MAX_PHYSICS_TICKS", None)
    assert max_ticks == 16, f"MAX_PHYSICS_TICKS must be 16, got {max_ticks!r}"
    _reset(sim8)
    for ticks in (1, 4, 16, 7, 16):
        body = sim8.control({"action": "set", "physics_ticks": ticks})
        assert body.get("physics_ticks") == ticks, (
            f"set physics_ticks={ticks} reflected as {body.get('physics_ticks')!r}"
        )
    body = sim8.control({"action": "set", "physics_ticks": 3, "steps_per_tick": 2, "max_tps": 15.0})
    assert body.get("physics_ticks") == 3 and body.get("steps_per_tick") == 2
    assert float(body.get("max_tps")) == 15.0
    for bad in (0, 17, -1, True, False, 1.5, "4", None):
        with pytest.raises(ValueError):
            sim8.control({"action": "set", "physics_ticks": bad})
    assert sim8.status()["physics_ticks"] == 3, "rejected set must not change physics_ticks"
