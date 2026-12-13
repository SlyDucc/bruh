"""Zero-recompile, bit-for-bit parity, and control-validation tests for the live sandbox."""

import random

import jax
import jax.numpy as jnp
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
    _reset,
    _soil_id,
    _spawn,
)

from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick
from evolutionary_neural_networks.viewer import sandbox_sim as sandbox_sim_module


def _mixed_kinds() -> list[str]:
    """Return the eight spawn kinds: two reactive (the vmapped-brain path) plus six others."""
    return ["reactive"] * 2 + [kind for kind in MIXED_KINDS if kind != "reactive"][:6]


_TICK_JITS: dict = {}


def _tick_jit(sim, passes, rates):
    """Return the shared jitted one-tick body for one sim's shape, passes, and rates."""
    chem = sim._chem
    key = (tuple(int(s) for s in sim._cells.material.shape), passes, rates, id(chem))
    fn = _TICK_JITS.get(key)
    if fn is None:

        def run(cells, rng_key, tick):
            return run_tick(cells, chem, rng_key, tick, passes=passes, rates=rates)

        fn = jax.jit(run)
        _TICK_JITS[key] = fn
    return fn


def _jitted_reference(sim, steps: int):
    """Cells/key/tick after `steps` steps, computed with the shared jitted tick body.

    Mirrors the contract rng discipline (split into 3, physics consumes the
    third key for `physics_ticks` ticks from the current tick, with the sim's
    enabled passes and rates from `status()`). The traced tick path is
    bit-identical to the eager tick loop per `matter.step.run_tick`.
    """
    status = sim.status()
    passes = tuple(p for p, on in zip(DEFAULT_PASSES, status["pass_enabled"], strict=False) if on)
    enabled_rates = tuple(r for r, on in zip(status["pass_rates"], status["pass_enabled"], strict=False) if on)
    rates = None if all(r == 1 for r in enabled_rates) else enabled_rates
    fn = _tick_jit(sim, passes, rates)
    cells, key, tick = sim._cells, sim._rng_key, int(status["tick"])
    n_ticks = int(status["physics_ticks"])
    for _ in range(steps):
        key, _, phys_key = jax.random.split(key, 3)
        for offset in range(n_ticks):
            cells = fn(cells, phys_key, jnp.asarray(tick + offset, jnp.int32))
        tick += n_ticks
    return cells, key, tick


@pytest.fixture(scope="module")
def sim8():
    """One shared 8x8x8 sim for the direct recompile tests; each test resets it.

    Setup pays the mixed-kind brain, physics, and shared-reference compiles
    once (mail 369 item 3: one shared tiny grid per file, module fixture);
    per-sim fn caches survive each test's reset. The sim is never started,
    so `step_once`/`control` run synchronously on the test thread.
    """
    sim = _make_sim(SMALL)
    _spawn(sim, _mixed_kinds(), SMALL, random.Random(202))
    sim.step_once()
    sim.step_once()
    _jitted_reference(sim, steps=1)
    yield sim


@pytest.fixture(scope="module")
def sim_zero():
    """One warmed 4x4x4 `preset=None` sim for the zero-agent parity test.

    Setup pays the physics and shared-reference compiles once, so the test
    call measures parity only. Parity is computed from the warmed state.
    """
    sim = _make_sim((4, 4, 4), preset=None, num_agents=8, physics_ticks=1)
    sim.step_once()
    _jitted_reference(sim, steps=1)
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


def test_zero_recompiles_mixed_agents_edits_and_tick_counts(sim8) -> None:
    """Mixed agents, interleaved edits, and two tick counts never recompile.

    Merged per mail 344 from the five 50-step tests: one warm-up, then
    four measured steps total across both tick counts (mail 369: one
    measured step per tick count still triggers any recompile, which
    happens on the first step after a change). Two reactive agents keep
    the vmapped-brain path in sandbox_runner (a kind with at least 2
    agents) exercised beside six other kinds.
    """
    _reset(sim8)
    assert _compile_count(sim8) >= 0
    rng = random.Random(202)
    kinds = _mixed_kinds()
    assert len(kinds) == 8
    _spawn(sim8, kinds, SMALL, rng)
    soil = _soil_id(sim8)
    sim8.control({"action": "set", "physics_ticks": 1})
    before = _warm_and_count(sim8)

    def edit_between(index: int) -> None:
        if index % 2 == 1:
            x, y, z = rng.randrange(1, SMALL[0] - 1), SMALL[1] - 2, rng.randrange(1, SMALL[2] - 1)
            sim8.control({"action": "edit", "edit": {"op": "paint", "x": x, "y": y, "z": z, "material": soil}})

    _assert_zero_recompiles(sim8, 2, between=edit_between, count_before=before)
    for ticks in (1, 4):
        body = sim8.control({"action": "set", "physics_ticks": ticks})
        assert body.get("physics_ticks") == ticks, (
            f"set physics_ticks={ticks} not reflected: {body.get('physics_ticks')!r}"
        )
        _assert_zero_recompiles(sim8, 1, count_before=_compile_count(sim8))
    assert _compile_count(sim8) == before, "changing physics_ticks must not recompile the physics JIT"
    _assert_status_contract(sim8.status())
    assert sim8.info().get("device") == _expected_device()


def test_zero_agent_fast_path_matches_full_path_bit_for_bit(sim_zero) -> None:
    """0-agent steps match a `run_ticks`-only reference on cells, bodies, and rng key.

    Uses `preset=None` so the default pass-rates contract (brief 273 section
    1.2 item 1) is exercised too: rates must be `DEFAULT_PASS_RATES`.
    Shrunk per mail 369: minimum grid (4 cubed, the `Config` floor), one
    step at `physics_ticks=1`, warmed shared fixture and jitted reference.
    Bit-exactness needs no more steps than that.
    """
    sim = sim_zero
    status = sim.status()
    assert status.get("pass_rates") == list(DEFAULT_PASS_RATES), (
        f"preset=None must default pass_rates to DEFAULT_PASS_RATES, got {status.get('pass_rates')!r}"
    )
    assert [bool(v) for v in status.get("pass_enabled", [])] == [True] * len(DEFAULT_PASS_RATES)
    _assert_status_contract(status)
    bodies_before = sim._bodies
    expected_cells, expected_key, expected_tick = _jitted_reference(sim, steps=1)
    before = _warm_and_count(sim, warm_steps=0)
    sim.step_once()
    _assert_cells_equal(expected_cells, sim._cells)
    _assert_bodies_equal(bodies_before, sim._bodies)
    np.testing.assert_array_equal(np.asarray(expected_key), np.asarray(sim._rng_key))
    assert sim.status()["tick"] == expected_tick
    assert _compile_count(sim) - before >= 0  # field exists; delta pinned by recompile tests


def test_single_tick_loop_matches_run_ticks_bit_for_bit(sim8) -> None:
    """Stepping at `physics_ticks=2` matches `run_ticks(..., 2)` bit-for-bit.

    The reference is computed with the shared jitted tick body from the
    warmed state; the sim reaches the same state through its single-tick
    JIT loop. Shrunk per mail 369: one step (two ticks) at physics_ticks 2
    on the shared warmed fixture.
    """
    _reset(sim8)
    sim8.control({"action": "set", "physics_ticks": 2})
    sim8.step_once()  # warm-up compiles; parity is measured from this state
    bodies_before = sim8._bodies
    expected_cells, expected_key, expected_tick = _jitted_reference(sim8, steps=1)
    before = _compile_count(sim8)
    sim8.step_once()
    _assert_cells_equal(expected_cells, sim8._cells)
    _assert_bodies_equal(bodies_before, sim8._bodies)
    np.testing.assert_array_equal(np.asarray(expected_key), np.asarray(sim8._rng_key))
    status = sim8.status()
    assert status["tick"] == expected_tick and status["physics_ticks"] == 2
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
