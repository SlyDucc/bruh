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
from evolutionary_neural_networks.viewer.sandbox import sim as sandbox_sim_module

pytestmark = pytest.mark.xdist_group("world")


def _mixed_kinds() -> list[str]:
    """Return the eight spawn kinds: two reactive (the vmapped-brain path) plus six others."""
    return ["reactive"] * 2 + [kind for kind in MIXED_KINDS if kind != "reactive"][:6]


@pytest.fixture(scope="module")
def sim8(canonical_sandbox_sim):
    """The session canonical sim, warmed with mixed kinds; each test resets it first.

    Setup pays the mixed-kind brain and physics compiles once in the
    fixture setup phase; per-sim fn caches survive each test's
    `reset_state`. The sim is never started, so `step_once` and
    `control` run synchronously on the test thread.

    Round-6 B (sim8 SETUP 2.94 s on gw1): the discarded fixture
    `_manual_reference` warm is gone. Its result was never read;
    the only parity user of `sim8` (`test_single_tick_loop...`)
    computes its own reference in the test body before capturing
    the compile count, and the canonical tick is a separate jit
    from the per-sim fns counted by `_compile_count`, so the
    zero-recompile asserts are unaffected by reading. The two
    warm `step_once` calls stay: they are what fills the per-sim
    fn caches that survive `reset_state`.
    """
    sim = canonical_sandbox_sim
    _reset(sim)
    _spawn(sim, _mixed_kinds(), SMALL, random.Random(202))
    sim.step_once()
    sim.step_once()
    yield sim


@pytest.fixture(scope="module")
def sim_zero(canonical_sandbox_sim):
    """The session canonical sim reset to zero agents at one tick, for parity.

    Setup pays the physics compile once, so the test call measures
    parity only. Parity is computed from the warmed state; the shared
    sim is reset here because other tests in this file (and session)
    may have dirtied it since. Round-6 B: the discarded fixture
    `_manual_reference` warm is gone for the same reason as in
    `sim8`; its only user computes its own reference in the test body.
    """
    sim = canonical_sandbox_sim
    _reset(sim)
    sim.control({"action": "set", "physics_ticks": 1})
    sim.step_once()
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

    Round3-over1s row: 10.0 s cold, 16 compiles, 4.3 s warm (execution).
    The module fixture already pays the mixed-kind warm-up steps in setup
    and the per-sim fn caches survive `reset_state`, so this test needs no
    warm-up steps of its own: one measured step at `physics_ticks=1` after
    an edit, and one at `physics_ticks=4` (mail 369: one measured step per
    tick count still triggers any recompile, which happens on the first
    step after a change). Two reactive agents keep the vmapped-brain path
    in sandbox/runner.py (a kind with at least 2 agents) exercised beside
    six other kinds.
    """
    _reset(sim8)
    assert _compile_count(sim8) >= 0
    rng = random.Random(202)
    kinds = _mixed_kinds()
    assert len(kinds) == 8
    _spawn(sim8, kinds, SMALL, rng)
    soil = _soil_id(sim8)
    body = sim8.control({"action": "set", "physics_ticks": 1})
    assert body.get("physics_ticks") == 1, f"set physics_ticks=1 not reflected: {body.get('physics_ticks')!r}"
    before = _compile_count(sim8)
    x, y, z = rng.randrange(1, SMALL[0] - 1), SMALL[1] - 2, rng.randrange(1, SMALL[2] - 1)
    sim8.control({"action": "edit", "edit": {"op": "paint", "x": x, "y": y, "z": z, "material": soil}})
    _assert_zero_recompiles(sim8, 1, count_before=before)
    body = sim8.control({"action": "set", "physics_ticks": 4})
    assert body.get("physics_ticks") == 4, f"set physics_ticks=4 not reflected: {body.get('physics_ticks')!r}"
    _assert_zero_recompiles(sim8, 1, count_before=_compile_count(sim8))
    assert _compile_count(sim8) == before, "changing physics_ticks must not recompile the physics JIT"
    _assert_status_contract(sim8.status())
    assert sim8.info().get("device") == _expected_device()


def test_preset_none_constructor_defaults_pass_rates(chem) -> None:
    """`preset=None` constructor defaults `pass_rates` to `DEFAULT_PASS_RATES` (mail 383 item 2).

    The 4-cubed sim is built with `warmup=False` and never stepped, so no physics compiles: `status()`
    right after construction must already report the sandbox/sim.py constructor defaults, every pass enabled.
    """
    sim = _make_sim((4, 4, 4), preset=None, warmup=False, chem=chem)
    status = sim.status()
    assert status["pass_rates"] == list(DEFAULT_PASS_RATES)
    assert [bool(v) for v in status["pass_enabled"]] == [True] * len(DEFAULT_PASS_RATES)


def test_zero_agent_fast_path_matches_full_path_bit_for_bit(sim_zero, canonical_run_tick) -> None:
    """0-agent steps match the canonical `run_tick` reference on cells, bodies, and rng key.

    The canonical sim's empty preset defaults rates to `DEFAULT_PASS_RATES`
    with every pass enabled (brief 273 section 1.2 item 1), exercised here
    on the canonical 8-cubed grid at `physics_ticks=1` with no living
    agents. Dev reference from round 2: the 4-cubed `preset=None` sim;
    the empty preset takes the same default-rates path (`_apply_scene_locked`
    adopts the scene rates), so the asserts below are unchanged.
    """
    sim = sim_zero
    status = sim.status()
    assert status.get("pass_rates") == list(DEFAULT_PASS_RATES), (
        f"empty preset must default pass_rates to DEFAULT_PASS_RATES, got {status.get('pass_rates')!r}"
    )
    assert [bool(v) for v in status.get("pass_enabled", [])] == [True] * len(DEFAULT_PASS_RATES)
    _assert_status_contract(status)
    bodies_before = sim._bodies
    expected_cells, expected_key, expected_tick = _manual_reference(sim, steps=1, canonical_run_tick=canonical_run_tick)
    before = _warm_and_count(sim, warm_steps=0)
    sim.step_once()
    _assert_cells_equal(expected_cells, sim._cells)
    _assert_bodies_equal(bodies_before, sim._bodies)
    np.testing.assert_array_equal(np.asarray(expected_key), np.asarray(sim._rng_key))
    assert sim.status()["tick"] == expected_tick
    assert _compile_count(sim) - before >= 0  # field exists; delta pinned by recompile tests


def test_single_tick_loop_matches_run_ticks_bit_for_bit(sim8, canonical_run_tick) -> None:
    """Stepping at `physics_ticks=2` matches `run_ticks(..., 2)` bit-for-bit.

    The reference is computed with the session canonical tick from the
    warmed state; the sim reaches the same state through its single-tick
    JIT loop. Shrunk per mail 369: one step (two ticks) at physics_ticks 2
    on the shared warmed fixture.
    """
    _reset(sim8)
    sim8.control({"action": "set", "physics_ticks": 2})
    sim8.step_once()  # warm-up compiles; parity is measured from this state
    bodies_before = sim8._bodies
    expected_cells, expected_key, expected_tick = _manual_reference(
        sim8, steps=1, canonical_run_tick=canonical_run_tick
    )
    before = _compile_count(sim8)
    sim8.step_once()
    _assert_cells_equal(expected_cells, sim8._cells)
    _assert_bodies_equal(bodies_before, sim8._bodies)
    np.testing.assert_array_equal(np.asarray(expected_key), np.asarray(sim8._rng_key))
    status = sim8.status()
    assert status["tick"] == expected_tick and status["physics_ticks"] == 2
    assert _compile_count(sim8) == before, "single-tick loop must not recompile across steps"


def test_set_physics_ticks_control_and_validation(sim8) -> None:
    """`set` accepts physics_ticks 1..16, reflects it in status, and rejects bad values.

    Restores the `steps_per_tick` and `max_tps` defaults in a `finally` (mail 383 item 3): `reset_state`
    does not restore them, so they would otherwise leak into later tests on the shared canonical sim.
    """
    max_ticks = getattr(sandbox_sim_module, "MAX_PHYSICS_TICKS", None)
    assert max_ticks == 16, f"MAX_PHYSICS_TICKS must be 16, got {max_ticks!r}"
    _reset(sim8)
    try:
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
    finally:
        sim8.control(
            {
                "action": "set",
                "steps_per_tick": sandbox_sim_module.DEFAULT_STEPS_PER_TICK,
                "max_tps": sandbox_sim_module.DEFAULT_MAX_TPS,
            }
        )
