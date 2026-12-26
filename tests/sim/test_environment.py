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
from evolutionary_neural_networks.matter.scripted import RandomAgent
from evolutionary_neural_networks.matter.world import (
    WorldConfig,
    act_step,
    brain_io,
    environment,
    init_world,
    reset_bodies,
    resolve_step,
    step_world,
)
from sim import native
from sim.cells import Config, initial_cells
from sim.chemistry import compile_catalog
from sim.fluids.flow import enable_flow


def _native_calls(lowered):
    hlo = lowered.as_text()
    for name in ("sim_reset", "bruh_observe", "sim_step"):
        assert f"custom_call @{name}(" in hlo
    assert "xla_python" not in hlo


def test_standalone_sensors_use_the_same_native_projection():
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 6, 6), max_agents=3)
    state = environment.reset(cfg, chem, jax.random.key(29))
    assert state.bodies.alive.all()
    program = jax.jit(lambda c, b: sense_all(c, b, chem, cfg.body)).lower(state.cells, state.bodies)
    assert "custom_call @bruh_observe(" in program.as_text()
    actual = program.compile()(state.cells, state.bodies)
    obs = environment.observe(state, chem, cfg.body)
    _same(actual, (obs.spatial, obs.scalar, obs.aim_features))
    # The JAX reference pools cells in a different order for a single world. Use the training batch order.
    cells, bodies = jax.tree.map(lambda x: jnp.stack((x, x)), (state.cells, state.bodies))
    with native.reference():
        expected = jax.jit(jax.vmap(lambda c, b: sense_all(c, b, chem, cfg.body)))(cells, bodies)
    _same(actual, jax.tree.map(lambda x: x[0], expected))


@pytest.mark.parametrize("rays", [False, True])
def test_observations_survive_batch_reordering_and_compaction(rays):
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 6, 8), max_agents=1, body=BodyConfig(vision_rays=rays))
    state = environment.reset(cfg, chem, jax.random.key(1), spawn_pos=[[3, 2, 3]])
    ahead = (4, 2, 3)
    soil = state.cells.replace(material=state.cells.material.at[ahead].set(chem.names.index("soil")))
    dry = state._replace(cells=soil)
    wet = state._replace(cells=soil.replace(moisture=soil.moisture.at[ahead].set(19)))

    def observe(frame):
        return environment.observe(frame, chem, cfg.body)

    def pair(a, b):
        return jax.tree.map(lambda x, y: jnp.stack((x, y)), a, b)

    single = jax.jit(observe)
    batch = jax.jit(jax.vmap(observe))
    lighter, darker = single(dry), single(wet)
    assert (lighter.aim_features[0, :3] > darker.aim_features[0, :3]).all()
    _same(batch(pair(dry, wet)), pair(lighter, darker))
    _same(batch(pair(wet, dry)), pair(darker, lighter))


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


def test_observation_depends_only_on_current_physical_state():
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 6, 6), max_agents=2)
    state = init_world(cfg, chem, make_brain(matter_brain_config()), jax.random.key(8))
    changed = state.replace(last_reward_delta=jnp.array([-999.0, 999.0]))
    obs = environment.observe(state, chem, cfg.body)
    _same(obs, environment.observe(changed, chem, cfg.body))
    assert obs._fields == ("spatial", "scalar", "aim_features")


@pytest.mark.parametrize("fluid", [False, True])
def test_direct_policy_receives_only_the_current_frame(fluid):
    chem = compile_catalog()
    body = BodyConfig(initial_energy=0.5, max_health=1.0)
    cfg = WorldConfig(Config(8, 6, 6), body=body, max_agents=2, physics_ticks=1, fluid_flow=fluid)

    def two_steps(key, actions):
        state = environment.reset(cfg, chem, key)
        first = environment.step(state, actions, chem, cfg)
        obs = environment.observe(first, chem, body)
        last = environment.step(first, actions, chem, cfg)
        return state, first, obs, last

    keys = jax.random.split(jax.random.key(1), 2)
    actions = environment.Actions(
        jnp.zeros((2, 2, 6)).at[0, :, 1].set(jnp.nan),
        jnp.full((2, 2), 255, jnp.uint8),
        jnp.full((2, 2, 1), jnp.inf),
    )
    program = jax.jit(jax.vmap(two_steps)).lower(keys, actions)
    _native_calls(program)
    run = program.compile()
    state, first, obs, last = run(keys, actions)
    _same((state, first, obs, last), run(keys, jax.tree.map(jnp.zeros_like, actions)))
    for frame in (state, first, last):
        assert frame._fields == ("cells", "bodies", "key", "tick", "step")
    np.testing.assert_array_equal(state.bodies.energy, 0.5)
    np.testing.assert_array_equal(first.bodies.energy, 0.25)
    np.testing.assert_array_equal(last.bodies.energy, 0.0)
    np.testing.assert_array_equal(first.bodies.alive, True)
    np.testing.assert_array_equal(last.bodies.alive, False)
    assert np.isfinite(obs.spatial).all()
    assert np.isfinite(obs.scalar).all()


def test_brain_output_decoding_is_separate_from_physical_controls():
    scores = jnp.zeros((4, 15)).at[:, 6].set(0.75).at[:, 13:].set(jnp.array([-2.0, 0.5]))
    scores = scores.at[0, 1].set(jnp.inf).at[0, 9].set(jnp.nan)
    scores = scores.at[1, 8:10].set(1.0).at[2, 11].set(2.0).at[2, 12].set(3.0).at[3, 12].set(0.5)
    controls = jax.jit(brain_io.decode_actions)(scores)
    assert controls.motion.shape == (4, 6)
    assert controls.interaction.dtype == jnp.uint8
    np.testing.assert_array_equal(controls.motion, 0.0)
    np.testing.assert_array_equal(controls.interaction, [0, 1, 4, 5])
    np.testing.assert_array_equal(controls.signal, [[0.75, -1.0, 0.5]] * 4)


def _same(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for (path, a), b in zip(jax.tree.leaves_with_path(actual), jax.tree.leaves(expected), strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), jax.tree_util.keystr(path)


@pytest.mark.parametrize(("batch", "x64"), [((), False), ((2, 3), True)])
def test_idle_and_mixed_worlds_match_full_step(batch, x64):
    """One live body anywhere in the batch must keep the regular action path."""
    with jax.enable_x64(x64):
        chem = compile_catalog()
        body = BodyConfig(signal_channels=3)
        cfg = WorldConfig(Config(6, 6, 6), body=body, max_agents=2, physics_ticks=2)
        brain = RandomAgent()
        cells = initial_cells(cfg.grid, chem)
        cells = cells.replace(material=cells.material.at[3, 4, 3].set(chem.names.index("sand")))
        state = init_world(cfg, chem, brain, jax.random.key(19), cells=cells)
        state = state.replace(
            last_reward_delta=jnp.array([-3.0, -1.0], jnp.float32),
            bodies=state.bodies.replace(signal=jnp.ones_like(state.bodies.signal)),
            tick=jnp.int32(10),
            step=jnp.int32(5),
        )
        state = jax.tree.map(lambda x: jnp.broadcast_to(x, (*batch, *x.shape)), state)

        def lower(events):
            def step(s):
                after, metrics = step_world(s, {}, chem, brain, cfg, jnp.int32(7), 3, record_events=events)
                if events:
                    del metrics["action_events"]
                return after, metrics

            for _ in batch:
                step = jax.vmap(step)
            return jax.jit(step).lower(state)

        program = lower(False)
        assert ("stablehlo.case" in program.as_text()) == (jax.default_backend() == "gpu")
        run = program.compile()
        # Event recording always evaluates the full action sequence.
        full = lower(True).compile()
        dead = jnp.zeros_like(state.bodies.alive)
        for alive in (dead, dead.at[(-1,) * dead.ndim].set(True)):
            before = state.replace(bodies=state.bodies.replace(alive=alive))
            after, metrics = run(before)
            _same((after, metrics), full(before))
            np.testing.assert_array_equal(after.tick, 12)
            np.testing.assert_array_equal(after.step, 6)
            assert not np.array_equal(after.cells.material, before.cells.material)
            if not alive.any():
                _same(after.brain_carry, before.brain_carry)
                for value in metrics.values():
                    np.testing.assert_array_equal(value, 0)


def test_growing_brain_event_replay():
    """Event recording must preserve the commands, feedback and state of a long rollout."""
    from evolutionary_neural_networks.matter.world.step import observe_world
    from evolutionary_neural_networks.scenarios.stage_common import random_population
    from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells

    chem = compile_catalog()
    cfg = WorldConfig(Config(16, 12, 16), max_agents=4, physics_ticks=1)
    brain = make_brain(matter_brain_config())
    genomes = random_population(brain, cfg.max_agents, 0)
    states = []
    for seed in (1000, 1001):
        cells, spots = build_demo_cells(cfg.grid, chem, seed)
        spawn = spots[np.linspace(0, len(spots) - 1, cfg.max_agents).round().astype(int)]
        states.append(init_world(cfg, chem, brain, jax.random.PRNGKey(seed), spawn, cells))
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)

    def run(events):
        def rollout(state, genes):
            def step(s, t):
                after, metrics = step_world(s, genes, chem, brain, cfg, rate_tick=t, record_events=events)
                if events:
                    del metrics["action_events"]
                obs = observe_world(s, chem, cfg)
                logits, _ = brain_io.brain_actions(brain, cfg.body, genes, s.brain_carry, obs, s.bodies.alive)
                return after, (metrics, after.bodies, obs, brain_io.decode_actions(logits))

            return jax.lax.scan(step, state, jnp.arange(240, dtype=jnp.int32))

        program = jax.jit(jax.vmap(rollout, (0, None))).lower(batch, genomes)
        options = {"xla_gpu_autotune_level": 0} if jax.default_backend() == "gpu" else None
        return program.compile(compiler_options=options)(batch, genomes)

    _same(run(False), run(True))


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


def test_compiled_reset_leaves_only_the_blocked_world_empty():
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 6, 8), max_agents=2)
    cells = initial_cells(cfg.grid, chem)
    blocked = cells.material.at[:, 1, :].set(chem.names.index("rock"))

    def reset(material):
        return environment.reset(cfg, chem, jax.random.key(3), cells=cells.replace(material=material))

    frame = jax.jit(jax.vmap(reset))(jnp.stack((blocked, cells.material)))
    np.testing.assert_array_equal(frame.bodies.alive, [[False, False], [True, True]])
    np.testing.assert_array_equal(frame.bodies.pos[0], 1)


@pytest.mark.parametrize("fluid", [False, True])
def test_push_exchanges_the_two_parcels_in_native_and_split_steps(fluid):
    chem = compile_catalog()
    cfg = WorldConfig(Config(6, 6, 6), max_agents=1, physics_ticks=0, fluid_flow=fluid)
    state = environment.reset(cfg, chem, jax.random.key(7), spawn_pos=[(1, 1, 1)])
    target, beyond = (2, 1, 1), (3, 1, 1)
    cells = state.cells
    cells = cells.replace(
        material=cells.material.at[target].set(chem.names.index("wood")),
        temp=cells.temp.at[target].set(360).at[beyond].set(12),
        charge=cells.charge.at[target].set(5).at[beyond].set(-3),
        age=cells.age.at[target].set(21).at[beyond].set(47),
        burn=cells.burn.at[target].set(7),
        moisture=cells.moisture.at[target].set(19),
        dig_progress=cells.dig_progress.at[target].set(2).at[beyond].set(1),
    )
    logits = jnp.zeros((1, 13), jnp.float32).at[0, 12].set(1)
    after = environment.step(state._replace(cells=cells), brain_io.decode_actions(logits), chem, cfg)
    split = act_step(cells, state.bodies, logits, chem, cfg.body, state.key)
    _same(after.cells, split.resolved[0])
    for name in ("material", "temp", "charge", "age", "burn", "moisture"):
        before, moved = getattr(cells, name), getattr(after.cells, name)
        assert moved[beyond] == before[target], name
        assert moved[target] == before[beyond], name
    assert after.cells.dig_progress[target] == after.cells.dig_progress[beyond] == 0


def test_consecutive_pushes_update_pressure_only_where_density_changes():
    chem = compile_catalog()
    cfg = WorldConfig(Config(6, 6, 6), max_agents=2, physics_ticks=0)
    state = environment.reset(cfg, chem, jax.random.key(1), spawn_pos=[(1, 2, 2), (3, 2, 1)])
    key = jax.random.key(0)  # Push along +X and then +Z.
    logits = jnp.zeros((2, 13), jnp.float32).at[:, 12].set(1).at[1, 5].set(1)
    wood, rock = chem.names.index("wood"), chem.names.index("rock")
    middle, end = (3, 2, 2), (3, 2, 3)
    material = state.cells.material.at[1, 1, 2].set(rock).at[3, 1, 1].set(rock).at[2, 2, 2].set(wood)

    def run(old, new):
        temp = state.cells.temp.at[middle].set(old).at[end].set(new)
        initial = enable_flow(state.cells.replace(material=material, temp=temp), chem)
        cells = initial.replace(
            pressure_pa=initial.pressure_pa.at[3, 1:4, 2].set(jnp.array([41, 40, 42], jnp.float32)),
            velocity_m_s=initial.velocity_m_s.at[1:, *middle].set(jnp.array([3, 4], jnp.float32)),
        )
        start = state._replace(cells=cells, key=key)
        after = environment.step(start, brain_io.decode_actions(logits), chem, replace(cfg, fluid_flow=True)).cells
        split = act_step(cells, state.bodies, logits, chem, cfg.body, key).resolved[0]
        fresh = enable_flow(state.cells.replace(material=after.material, temp=after.temp), chem)
        return after, split, fresh.pressure_pa

    # Adjacent bfloat16 temperatures give equal air densities at a and b, then a one-ULP change at c.
    a, b, c = jnp.array([0x38DF, 0x38E0, 0x38E1], jnp.uint16).view(jnp.bfloat16)
    # Fast CUDA division used to return zero for both of these finite temperatures.
    hot, hotter = jnp.array([0x7E81, 0x7E82], jnp.uint16).view(jnp.bfloat16)
    old, new = jnp.array([[12, b, hot, a, 12, -240], [100, c, hotter, b, 12, -208]], jnp.bfloat16)
    after, split, fresh = jax.jit(jax.vmap(run))(old, new)
    _same(after, split)
    np.testing.assert_array_equal(after.material[:, *end], wood)
    np.testing.assert_array_equal(after.temp[:, *middle], new)
    np.testing.assert_array_equal(after.pressure_pa[:3, 3, 1:3, 2], fresh[:3, 3, 1:3, 2])
    np.testing.assert_array_equal(after.pressure_pa[3:, 3, 1:3, 2], [[41, 40]] * 3)
    np.testing.assert_array_equal(after.pressure_pa[:, 3, 3, 2], 42)
    np.testing.assert_array_equal(after.velocity_m_s[:, 1, *middle], 3)
    np.testing.assert_array_equal(after.velocity_m_s[:, 2, *middle], 0)
