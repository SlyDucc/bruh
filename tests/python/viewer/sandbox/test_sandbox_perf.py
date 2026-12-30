"""Bit-for-bit parity, and control-validation tests for the live sandbox."""

import random

import numpy as np
import pytest
from _sandbox_perf_helpers import (
    MIXED_KINDS,
    SMALL,
    _assert_bodies_equal,
    _assert_status_contract,
    _expected_device,
    _make_sim,
    _manual_reference,
    _soil_id,
    _spawn,
)
from _scene_assertions import assert_record_equal

from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES
from evolutionary_neural_networks.tensors import as_numpy
from evolutionary_neural_networks.viewer.sandbox import sim as sandbox_sim_module

pytestmark = pytest.mark.xdist_group("world")


def _mixed_kinds() -> list[str]:
    """Return the eight spawn kinds: two reactive (the vmapped-brain path) plus six others."""
    return ["reactive"] * 2 + [kind for kind in MIXED_KINDS if kind != "reactive"][:6]


def test_mixed_agents_edits_and_tick_counts(sandbox_sim) -> None:
    """Interleave edits and changes to the tick count with mixed and repeated brain kinds."""
    sim8 = sandbox_sim
    rng = random.Random(202)
    kinds = _mixed_kinds()
    assert len(kinds) == 8
    _spawn(sim8, kinds, SMALL, rng)
    soil = _soil_id(sim8)
    body = sim8.control({"action": "set", "physics_ticks": 1})
    assert body.get("physics_ticks") == 1, f"set physics_ticks=1 not reflected: {body.get('physics_ticks')!r}"
    x, y, z = rng.randrange(1, SMALL[0] - 1), SMALL[1] - 2, rng.randrange(1, SMALL[2] - 1)
    sim8.control({"action": "edit", "edit": {"op": "paint", "x": x, "y": y, "z": z, "material": soil}})
    assert sim8.step_once()
    assert sim8.status()["tick"] == 1
    body = sim8.control({"action": "set", "physics_ticks": 4})
    assert body.get("physics_ticks") == 4, f"set physics_ticks=4 not reflected: {body.get('physics_ticks')!r}"
    assert sim8.step_once()
    assert sim8.status()["tick"] == 5 and not sim8._brains._vmap_bad
    _assert_status_contract(sim8.status())
    assert sim8.info().get("device") == _expected_device()


def test_preset_none_constructor_defaults_pass_rates(chem) -> None:
    """`preset=None` constructor defaults `pass_rates` to `DEFAULT_PASS_RATES`."""
    sim = _make_sim((4, 4, 4), preset=None, chem=chem)
    status = sim.status()
    assert status["pass_rates"] == list(DEFAULT_PASS_RATES)
    assert [bool(v) for v in status["pass_enabled"]] == [True] * len(DEFAULT_PASS_RATES)


def test_zero_agent_fast_path_matches_full_path_bit_for_bit(sandbox_sim) -> None:
    """0-agent steps match the canonical `run_tick` reference on cells, bodies, and rng key.

    The fixture sets `DEFAULT_PASS_RATES` with every pass enabled, exercised here
    on the canonical 8-cubed grid at `physics_ticks=1` with no living agents.
    """
    sim = sandbox_sim
    sim.control({"action": "set", "physics_ticks": 1})
    sim.control({"action": "passes", "rates": list(DEFAULT_PASS_RATES)})
    status = sim.status()
    assert status.get("pass_rates") == list(DEFAULT_PASS_RATES), (
        f"the reference needs DEFAULT_PASS_RATES, got {status.get('pass_rates')!r}"
    )
    assert [bool(v) for v in status.get("pass_enabled", [])] == [True] * len(DEFAULT_PASS_RATES)
    _assert_status_contract(status)
    bodies_before = sim._state._bodies
    expected_cells, expected_key, expected_tick = _manual_reference(sim, steps=1)
    sim.step_once()
    assert_record_equal(expected_cells, sim._state._cells)
    _assert_bodies_equal(bodies_before, sim._state._bodies)
    np.testing.assert_array_equal(as_numpy(expected_key), as_numpy(sim._state._rng_key))
    assert sim.status()["tick"] == expected_tick


def test_single_tick_loop_matches_run_ticks_bit_for_bit(sandbox_sim) -> None:
    """Stepping at `physics_ticks=2` matches `run_ticks(..., 2)` bit-for-bit."""
    sim8 = sandbox_sim
    sim8.control({"action": "set", "physics_ticks": 2})
    sim8.control({"action": "passes", "rates": list(DEFAULT_PASS_RATES)})
    sim8.step_once()
    bodies_before = sim8._state._bodies
    expected_cells, expected_key, expected_tick = _manual_reference(sim8, steps=1)
    sim8.step_once()
    assert_record_equal(expected_cells, sim8._state._cells)
    _assert_bodies_equal(bodies_before, sim8._state._bodies)
    np.testing.assert_array_equal(as_numpy(expected_key), as_numpy(sim8._state._rng_key))
    status = sim8.status()
    assert status["tick"] == expected_tick and status["physics_ticks"] == 2


def test_set_physics_ticks_control_and_validation(sandbox_sim) -> None:
    """`set` accepts physics_ticks 1..16, reflects it in status, and rejects bad values."""
    max_ticks = getattr(sandbox_sim_module, "MAX_PHYSICS_TICKS", None)
    assert max_ticks == 16, f"MAX_PHYSICS_TICKS must be 16, got {max_ticks!r}"
    sim8 = sandbox_sim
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
