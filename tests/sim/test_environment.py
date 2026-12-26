"""Exercise direct and learned policies against the same native environment calls."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import ARCHITECTURES, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.matter.agents import BodyConfig
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.world import (
    WorldConfig,
    act_step,
    environment,
    init_world,
    reset_bodies,
    resolve_step,
    step_world,
)
from sim import native
from sim.cells import Config, initial_cells
from sim.chemistry import compile_catalog


def _native_calls(lowered):
    hlo = lowered.as_text()
    for name in ("sim_reset", "sim_observe", "sim_step"):
        assert f"custom_call @{name}(" in hlo
    assert "xla_python" not in hlo


def test_standalone_sensors_use_the_same_native_projection():
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 6, 6), max_agents=3)
    state, failed = environment.reset(cfg, chem, jax.random.key(29))
    assert not failed
    program = jax.jit(lambda c, b: sense_all(c, b, chem, cfg.body)).lower(state.cells, state.bodies)
    assert "custom_call @sim_observe(" in program.as_text()
    actual = program.compile()(state.cells, state.bodies)
    obs = environment.observe(state, chem, cfg.body)
    _same(actual, (obs.spatial, obs.scalar, obs.aim_features))
    with native.reference():
        expected = jax.jit(lambda c, b: sense_all(c, b, chem, cfg.body))(state.cells, state.bodies)
    _same(actual, expected)


def test_action_snapshot_is_optional_and_split_actions_are_safe():
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 6, 6), max_agents=2)
    brain = make_brain(matter_brain_config())
    state = init_world(cfg, chem, brain, jax.random.key(7))
    logits = jnp.zeros((2, 13)).at[0, 6].set(jnp.inf).at[1, 1].set(jnp.nan).at[1, 6].set(-99.0)
    safe = jnp.where(jnp.isfinite(logits), jnp.clip(logits, -1, 1), 0)

    def split(actions):
        return act_step(state.cells, state.bodies, actions, chem, cfg.body, state.key, record_events=True)

    _same(split(logits), split(safe))
    args = state, logits, state.brain_carry, chem, cfg
    after, food, full = resolve_step(*args, record_events=True)
    compact, meals, events = resolve_step(*args, record_events=True, snapshot=False)
    assert len(full) == 4 and len(events) == 1
    _same((after, food, full[-1]), (compact, meals, events[0]))
    assert resolve_step(*args, snapshot=False)[2] == ()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_brain_rollout(architecture):
    chem = compile_catalog()
    config = matter_brain_config(architecture=architecture, scalar_inputs=21, n_outputs=15)
    brain = make_brain(config)
    body = BodyConfig(signal_channels=3)
    cfg = WorldConfig(Config(6, 6, 6), body=body, max_agents=2, physics_ticks=2)

    def rollout(key):
        state = init_world(cfg, chem, brain, key)
        genome = brain.init(key, brain.initialize_carry(key, None), BrainObs.zeros(config))
        population = jax.tree.map(lambda a: jnp.stack((a, a)), genome)

        def advance(s, _):
            return step_world(s, population, chem, brain, cfg)

        return jax.lax.scan(advance, state, None, length=3)

    keys = jax.random.split(jax.random.key(17), 2)
    program = jax.jit(jax.vmap(rollout)).lower(keys)
    _native_calls(program)
    state, metrics = program.compile()(keys)
    np.testing.assert_array_equal(state.tick, [6, 6])
    np.testing.assert_array_equal(state.step, [3, 3])
    assert state.bodies.signal.shape == (2, 2, 3)
    assert metrics["reward_delta"].shape == (2, 3, 2)
    assert np.isfinite(metrics["reward_delta"]).all()
    np.testing.assert_array_equal(metrics["reward_delta"][:, -1], state.last_reward_delta)


@pytest.mark.parametrize("fluid", [False, True])
def test_direct_policy_and_terminal_flags(fluid):
    chem = compile_catalog()
    body = BodyConfig(initial_energy=0.5, max_health=1.0)
    cfg = WorldConfig(Config(8, 6, 6), body=body, max_agents=2, physics_ticks=1, fluid_flow=fluid)

    def two_steps(key, actions):
        state, failed = environment.reset(cfg, chem, key)
        first = environment.step(state, actions, chem, cfg)
        obs = environment.observe(first.frame, chem, body)
        last = environment.step(first.frame, actions, chem, cfg)
        return failed, first, obs, last

    keys = jax.random.split(jax.random.key(1), 2)
    actions = jnp.zeros((2, 2, 13)).at[0, :, 6].set(jnp.inf).at[0, :, 1].set(jnp.nan).at[0, :, 7].set(30.0)
    program = jax.jit(jax.vmap(two_steps)).lower(keys, actions)
    _native_calls(program)
    run = program.compile()
    failed, first, obs, last = run(keys, actions)
    clean = jnp.where(jnp.isfinite(actions), jnp.clip(actions, -1, 1), 0)
    expected = run(keys, clean)
    _same((failed, first, obs, last), expected)
    np.testing.assert_array_equal(failed, False)
    np.testing.assert_array_equal(first.done, False)
    np.testing.assert_array_equal(last.done, True)
    np.testing.assert_array_equal(obs.reward_delta, first.frame.last_reward_delta)
    assert np.isfinite(obs.spatial).all()
    assert np.isfinite(obs.scalar).all()


def _same(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for (path, a), b in zip(jax.tree.leaves_with_path(actual), jax.tree.leaves(expected), strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), jax.tree_util.keystr(path)


def test_reset_matches_original_world_and_preserves_custom_cells():
    chem = compile_catalog()
    brain = make_brain(matter_brain_config())
    cfg = WorldConfig(Config(8, 6, 8), max_agents=3)
    cells = initial_cells(cfg.grid, chem)
    cells = cells.replace(material=cells.material.at[1, 1, 1].set(chem.names.index("rock")))
    key = jax.random.key(19)
    persistent = replace(cfg, persist_world=True)
    spawn = jnp.array([[1, 2, 1], [3, 2, 3], [4, 3, 4]], jnp.int32)
    reset_fn = jax.jit(lambda s, k: reset_bodies(s, persistent, chem, brain, k, spawn))
    for initial in (None, cells):
        with native.reference():
            reference = init_world(cfg, chem, brain, key, cells=initial)
        state = init_world(cfg, chem, brain, key, cells=initial)
        _same(state, reference)
        state = state.replace(tick=jnp.int32(512), step=jnp.int32(17))
        with native.reference():
            expected = reset_bodies(state, persistent, chem, brain, key, spawn)
        reset = reset_fn(state, key)
        _same(reset, expected)
        _same(reset.cells, state.cells)
        assert int(reset.tick) == 512 and int(reset.step) == 0


@pytest.mark.parametrize("persistent", [False, True])
def test_eager_world_reset_rejects_a_blocked_floor(persistent):
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 6, 8), max_agents=2, persist_world=persistent)
    brain = make_brain(matter_brain_config())
    key = jax.random.key(3)
    state = init_world(cfg, chem, brain, key)
    blocked = state.cells.replace(material=state.cells.material.at[:, 1, :].set(chem.names.index("rock")))
    with pytest.raises(AssertionError, match="floor row holds 0 passable cells, need 2"):
        if persistent:
            reset_bodies(state.replace(cells=blocked), cfg, chem, brain, key)
        else:
            init_world(cfg, chem, brain, key, cells=blocked)


def test_compiled_reset_reports_placement_failure_per_world():
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 6, 8), max_agents=2)
    cells = initial_cells(cfg.grid, chem)
    blocked = cells.material.at[:, 1, :].set(chem.names.index("rock"))

    def reset(material):
        return environment.reset(cfg, chem, jax.random.key(3), cells=cells.replace(material=material))

    frame, failed = jax.jit(jax.vmap(reset))(jnp.stack((blocked, cells.material)))
    np.testing.assert_array_equal(failed, [True, False])
    np.testing.assert_array_equal(frame.bodies.alive, [[False, False], [True, True]])
    np.testing.assert_array_equal(frame.bodies.pos[0], 1)
