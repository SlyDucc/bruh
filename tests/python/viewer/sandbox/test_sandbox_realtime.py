"""Contract tests for real-time sandbox speed: one physics call per step, one snapshot per frame, the speed cap."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_ticks
from evolutionary_neural_networks.viewer import matter_sim as matter_sim_module
from evolutionary_neural_networks.viewer.sandbox import controls as controls_module
from evolutionary_neural_networks.viewer.sandbox import sim as sandbox_sim_module

pytestmark = pytest.mark.xdist_group("world")


def _spawn_random(sim) -> None:
    """Spawn one random agent at the centre of the 8-cubed canonical grid."""
    sim.control({"action": "spawn_agent", "kind": "random", "x": 4, "y": 4, "z": 4, "facing": 0})


def _count_physics_calls(sim, calls: list) -> None:
    """Wrap the physics getter so each call of the returned physics fn appends to `calls`."""
    real_getter = sim._state.runner._get_physics_fn

    def wrapped(shape):
        fn = real_getter(shape)

        def run(*args):
            calls.append(args)
            return fn(*args)

        return run

    sim._state.runner._get_physics_fn = wrapped


def _restore_defaults(sim, getter) -> None:
    """Undo the getter hook and the speed settings: the canonical sim is shared by the whole session."""
    sim._state.runner._get_physics_fn = getter
    sim.control(
        {
            "action": "set",
            "physics_ticks": 4,
            "steps_per_tick": sandbox_sim_module.DEFAULT_STEPS_PER_TICK,
            "max_tps": sandbox_sim_module.DEFAULT_MAX_TPS,
        }
    )


@pytest.mark.parametrize("agents", [0, 1])
def test_one_physics_call_per_step(canonical_sandbox_sim, agents: int) -> None:
    """A step runs all of its physics ticks in one compiled call, with or without living agents."""
    sim = canonical_sandbox_sim
    sim.reset_state(42)
    getter = sim._state.runner._get_physics_fn
    calls: list = []
    try:
        for _ in range(agents):
            _spawn_random(sim)
        sim.control({"action": "set", "physics_ticks": 4})
        tick_before = sim.status()["tick"]
        _count_physics_calls(sim, calls)
        sim.step_once()
        assert len(calls) == 1, f"expected 1 physics call for 4 ticks, got {len(calls)}"
        assert sim.status()["tick"] == tick_before + 4
    finally:
        _restore_defaults(sim, getter)


def test_frame_of_several_steps_publishes_one_snapshot(canonical_sandbox_sim) -> None:
    """A frame of 4 steps encodes one snapshot (the last step) but keeps one history row per step."""
    sim = canonical_sandbox_sim
    sim.reset_state(42)
    getter = sim._state.runner._get_physics_fn
    try:
        _spawn_random(sim)
        sim.step_once()
        version_before = sim._state._version
        step_before = sim.status()["step"]
        rows_before = [row["step"] for row in sim._state._history]
        sim._state.publisher._step_iteration(sim._state._control_gen, 0, 4)
        assert sim._state._version == version_before + 1, "a 4-step frame must publish exactly one snapshot"
        assert json.loads(sim._state._snapshot_json)["step"] == step_before + 4
        new_rows = [row["step"] for row in sim._state._history if row["step"] not in rows_before]
        assert new_rows == [step_before + 1, step_before + 2, step_before + 3, step_before + 4]
    finally:
        _restore_defaults(sim, getter)


def test_speed_cap_is_60_and_default_is_30(canonical_sandbox_sim) -> None:
    """Both viewers accept up to 60 frames a second and default to 30."""
    sim = canonical_sandbox_sim
    getter = sim._state.runner._get_physics_fn
    assert controls_module.MAX_MAX_TPS == 60.0 and matter_sim_module.MAX_MAX_TPS == 60.0
    assert sandbox_sim_module.DEFAULT_MAX_TPS == 30.0 and matter_sim_module.DEFAULT_MAX_TPS == 30.0
    try:
        assert float(sim.control({"action": "set", "max_tps": 60.0})["max_tps"]) == 60.0
        with pytest.raises(ValueError):
            sim.control({"action": "set", "max_tps": 61.0})
    finally:
        _restore_defaults(sim, getter)


def test_select_rate_gate_matches_cond_bit_for_bit(chem) -> None:
    """Gating pass rates by select gives the same cells as `lax.cond`, over ticks where gated passes run and skip.

    Uses react (rate 2) and the rate-8 pass over ticks 5 to 8, with a traced start and count, on a 4-cubed grid.
    """
    cells, _ = matter_sim_module.build_demo_cells(Config(4, 4, 4), chem, 7)
    picks = (2, 6)
    passes = tuple(DEFAULT_PASSES[i] for i in picks)
    rates = tuple(DEFAULT_PASS_RATES[i] for i in picks)
    assert rates == (2, 8)

    def run(select):
        return jax.jit(lambda c, k, t, n: run_ticks(c, chem, k, t, n, passes=passes, rates=rates, select_rates=select))

    args = (cells, jax.random.PRNGKey(5), jnp.asarray(5, jnp.int32), jnp.asarray(4, jnp.int32))
    by_cond, by_select = run(False)(*args), run(True)(*args)
    for name in by_cond.__dataclass_fields__:
        left, right = getattr(by_cond, name), getattr(by_select, name)
        if left is None:
            assert right is None, name
            continue
        assert np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True), name
