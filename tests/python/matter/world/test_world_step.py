"""Tests for the layer 6 world step and rollout (ADR 0012, slice 7).
World steps use the session `canonical_step_world`. The rollout test is the
default GrowingBrain coverage. Jit-vs-jit runs under one flag set here and in `test_step_speed.py`.
"""

import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _schedule_helpers import _count_primitives
from matter_physics import native

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents.bodies import is_passable
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, rate_cycle_period
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, reset_bodies, run_steps, step_world
from evolutionary_neural_networks.matter.world.rollout import _run_steps_static_int
from evolutionary_neural_networks.matter.world.step import alive_means, food_energy_gain

pytestmark = pytest.mark.xdist_group("worldstep")  # own group: no fixtures shared with "world"

# Mirrors CANONICAL_WORLD_CFG in tests/python/conftest.py (8x8x8, 2 agents, 1 tick, pass rates on).
CFG = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1, use_pass_rates=True)
# Tiny grid only for the slow raw-eager parity sibling below.
SMALL = WorldConfig(grid=Config(4, 4, 4), max_agents=2, physics_ticks=1)
# Default floor-row spawns for CFG (8x8x8 air interior, 2 agents): indices 0 and 35 of the 36 floor cells.
SPAWN = np.array([[1, 1, 1], [6, 1, 6]], dtype=np.int32)
# Trace-once cache for _static_pass_counts variants (tracing, not compiling).
_PASS_COUNTS: dict = {}


def _np_stack(first, second):
    """Stack two trees leaf-wise on the host, then transfer once: zero eager compiles."""
    return jax.tree.map(lambda a, b: jnp.asarray(np.stack([np.asarray(a), np.asarray(b)])), first, second)


def _np_bcast(tree, shape_prefix):
    """Broadcast a tree to `shape_prefix` on the host, then transfer once: zero eager compiles."""

    def one(x):
        return jnp.asarray(np.array(np.broadcast_to(np.asarray(x), shape_prefix + x.shape)))

    return jax.tree.map(one, tree)


def _jitted_setup(chem, brain, cfg):
    """Return canonical state and genomes built under jit with numpy stacking."""
    init_fn = jax.jit(lambda key: init_world(cfg, chem, brain, key, spawn_pos=SPAWN))
    state0 = init_fn(jax.random.PRNGKey(0))
    stacked_s = _np_stack(state0, init_fn(jax.random.PRNGKey(1)))
    obs = BrainObs(
        spatial=jnp.zeros((54, 10)),
        scalar=jnp.ones((16,)),
        aim_features=jnp.zeros((10,)),
        reward_delta=jnp.zeros(()),
        born=jnp.zeros((), dtype=jnp.bool_),
    )
    genome = jax.jit(lambda rng: brain.init(rng, brain.initialize_carry(rng, None), obs))(jax.random.PRNGKey(2))
    return {
        "state0": state0,
        "stacked_s": stacked_s,
        "stacked_bcast": _np_bcast(state0, (2,)),
        "genomes": _np_bcast(genome, (2,)),
        "stacked_g": _np_bcast(genome, (2, 2)),
    }


@pytest.fixture(scope="session")
def canonical_setup(chem, canonical_brain):
    """Return the shared jitted canonical setup for the rollout, vmap, and pass-count tests."""
    return _jitted_setup(chem, canonical_brain, CFG)


def _genomes(brain, count: int, worlds: int = 1):
    """Return one genome broadcast over agents and worlds."""
    obs = BrainObs(
        spatial=jnp.zeros((54, 10)),
        scalar=jnp.ones((16,)),
        aim_features=jnp.zeros((10,)),
        reward_delta=jnp.zeros(()),
        born=jnp.zeros((), dtype=jnp.bool_),
    )
    carry = brain.initialize_carry(jax.random.PRNGKey(1), None)
    genome = brain.init(jax.random.PRNGKey(2), carry, obs)
    shape_prefix = (worlds, count) if worlds > 1 else (count,)
    return jax.tree.map(lambda x: jnp.broadcast_to(x, shape_prefix + x.shape), genome)


def _assert_same_state(first, second) -> None:
    """Assert two world states are bit-identical leaf by leaf."""
    for leaf_first, leaf_second in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf_first), np.asarray(leaf_second))


def _assert_close_state(first, second) -> None:
    """Assert states match leaf by leaf, with float fusion tolerance (non-floats bit-exact)."""
    for leaf_first, leaf_second in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
        first_arr, second_arr = np.asarray(leaf_first), np.asarray(leaf_second)
        if first_arr.dtype.kind == "f":
            np.testing.assert_allclose(first_arr, second_arr, rtol=1e-6, atol=1e-5)
        else:
            np.testing.assert_array_equal(first_arr, second_arr)


def test_init_world_defaults(chem, canonical_brain) -> None:
    assert canonical_brain.n_out == 13
    state = init_world(CFG, chem, canonical_brain, jax.random.PRNGKey(0))
    pos = np.asarray(state.bodies.pos)
    assert pos.shape == (2, 3)
    assert bool(np.all(pos[:, 1] == 1))
    assert bool(np.all((pos[:, 0] >= 1) & (pos[:, 0] <= 6) & (pos[:, 2] >= 1) & (pos[:, 2] <= 6)))
    passable = np.asarray(is_passable(state.cells.material[pos[:, 0], pos[:, 1], pos[:, 2]], chem))
    assert bool(np.all(passable))
    assert bool(np.all(state.bodies.alive)) and bool(np.all(state.bodies.grounded))
    alone = init_world(replace(CFG, max_agents=1), chem, canonical_brain, jax.random.PRNGKey(0))
    assert alone.bodies.pos.tolist() == [[4, 1, 1]]  # The middle of the 36 floor cells in x, z order.
    assert float(state.tick) == 0.0 and float(state.step) == 0.0
    assert state.last_reward_delta.shape == (2,)
    assert bool(jnp.all(state.last_reward_delta == 0.0))
    assert state.brain_carry["state"].shape == (2, canonical_brain.m)


def test_metrics_count_only_the_living(chem, canonical_brain) -> None:
    state = init_world(CFG, chem, canonical_brain, jax.random.PRNGKey(0))
    bodies = state.bodies.replace(
        alive=jnp.asarray([True, False]), energy=jnp.asarray([30.0, 50.0]), health=jnp.asarray([40.0, 70.0])
    )
    assert [float(value) for value in alive_means(bodies)] == [1.0, 30.0, 40.0]
    assert [float(value) for value in alive_means(bodies.replace(alive=jnp.zeros(2, bool)))] == [0.0, 0.0, 0.0]
    both = bodies.replace(alive=jnp.ones(2, bool))
    assert [float(value) for value in alive_means(both)] == [2.0, 40.0, 55.0]
    fed = both.replace(energy=both.energy + 5.0)
    np.testing.assert_array_equal(food_energy_gain(both, fed, jnp.asarray([9.0, 9.0])), [5.0, 5.0])
    np.testing.assert_array_equal(food_energy_gain(bodies, fed, jnp.asarray([9.0, 9.0])), [5.0, 0.0])
    np.testing.assert_array_equal(food_energy_gain(both, fed, jnp.asarray([0.0, 9.0])), [0.0, 5.0])
    np.testing.assert_array_equal(food_energy_gain(fed, both, jnp.asarray([9.0, 9.0])), [0.0, 0.0])


def test_rollout_jit_matches_loop_and_is_deterministic(
    chem, canonical_brain, canonical_step_world, canonical_setup
) -> None:
    """Jitted `run_steps` (2 steps, canonical) matches the canonical single-step loop; rerun is identical.

    Default GrowingBrain coverage; setup from the session `canonical_setup` fixture.
    """
    rollout_fn = jax.jit(lambda s, g: run_steps(s, g, chem, canonical_brain, CFG, 2))
    state, genomes = canonical_setup["state0"], canonical_setup["genomes"]
    loop_state, loop_metrics = state, None
    for _ in range(2):
        loop_state, loop_metrics = canonical_step_world(loop_state, genomes)
    jit_state, jit_metrics = rollout_fn(state, genomes)
    _assert_close_state(jit_state, loop_state)
    assert float(jit_state.tick) == 2.0 and float(jit_state.step) == 2.0
    for name in ("energy_mean", "health_mean"):
        assert float(jit_metrics[name][-1]) == float(loop_metrics[name])
    np.testing.assert_array_equal(np.asarray(jit_metrics["reward_delta"][-1]), np.asarray(loop_metrics["reward_delta"]))
    for arr in (jit_state.bodies.energy, jit_state.bodies.health, jit_state.last_reward_delta):
        assert bool(jnp.all(jnp.isfinite(arr)))
    again_state, _again_metrics = rollout_fn(state, genomes)
    _assert_same_state(again_state, jit_state)


@pytest.mark.slow
def test_single_step_disable_jit_matches_jit_slow(chem, canonical_brain) -> None:
    """Raw eager `step_world` under `disable_jit` matches the jitted step on the tiny grid (slow).

    Fast sibling: `test_rollout_jit_matches_loop_and_is_deterministic`. Eager-vs-jit
    under one flag set (default optimization under `--runslow`); eager compiles
    per primitive, which is why this stays slow.
    """
    step_fn = jax.jit(lambda s, g: step_world(s, g, chem, canonical_brain, SMALL))
    state = init_world(SMALL, chem, canonical_brain, jax.random.PRNGKey(0))
    genomes = _genomes(canonical_brain, 2)
    with jax.disable_jit():
        eager_state, eager_metrics = step_world(state, genomes, chem, canonical_brain, SMALL)
    jit_state, jit_metrics = step_fn(state, genomes)
    _assert_close_state(eager_state, jit_state)
    assert float(eager_state.step) == 1.0 and float(eager_state.tick) == 1.0
    assert float(eager_metrics["alive_count"]) == float(jit_metrics["alive_count"])


@pytest.mark.slow
def test_vmap_over_worlds_is_distinct_and_deterministic(chem, canonical_brain) -> None:
    states = [init_world(CFG, chem, canonical_brain, jax.random.PRNGKey(100 + i)) for i in range(4)]
    batched = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    genomes = _genomes(canonical_brain, 2, worlds=4)

    def one_world(one_state, one_genomes):
        final_state, _metrics = run_steps(one_state, one_genomes, chem, canonical_brain, CFG, 2)
        return final_state

    batched_fn = jax.jit(jax.vmap(one_world))
    first = batched_fn(batched, genomes)
    second = batched_fn(batched, genomes)
    _assert_same_state(first, second)
    keys = np.asarray(first.key).reshape(4, -1)
    assert len({tuple(row) for row in keys}) == 4
    assert bool(jnp.all(jnp.isfinite(first.bodies.energy)))
    assert bool(jnp.all(jnp.isfinite(first.bodies.health)))


def test_dead_agent_is_isolated(chem, canonical_brain, canonical_step_world) -> None:
    state = init_world(CFG, chem, canonical_brain, jax.random.PRNGKey(3))
    bodies = state.bodies.replace(
        alive=jnp.asarray([True, False]), energy=jnp.asarray([100.0, 42.0]), health=jnp.asarray([100.0, 33.0])
    )
    state = state.replace(bodies=bodies)
    genomes = _genomes(canonical_brain, 2)
    dead_leaves = [np.array(leaf[1]) for leaf in jax.tree.leaves(state.brain_carry)]
    dead_pos = np.asarray(state.bodies.pos[1])
    current = state
    for _ in range(3):
        current, metrics = canonical_step_world(current, genomes)
        assert float(metrics["alive_count"]) == 1.0
        np.testing.assert_array_equal(np.asarray(current.bodies.pos[1]), dead_pos)
        assert float(current.bodies.energy[1]) == 42.0
        assert float(current.bodies.health[1]) == 33.0
        for leaf, dead_leaf in zip(jax.tree.leaves(current.brain_carry), dead_leaves, strict=True):
            np.testing.assert_array_equal(np.asarray(leaf[1]), dead_leaf)
    assert bool(jnp.all(jnp.isfinite(current.bodies.energy[0])))
    assert bool(jnp.all(jnp.isfinite(current.bodies.health[0])))


def _compile_seconds(fn, *args) -> tuple[float, float]:
    """Return lowering seconds and total compile seconds for one jit graph."""
    started = time.perf_counter()
    lowered = jax.jit(fn).lower(*args)
    lowered_at = time.perf_counter()
    lowered.compile()
    return lowered_at - started, time.perf_counter() - started


@pytest.mark.slow
def test_compile_lowering_stays_flat(chem, canonical_brain) -> None:
    """Lowering stays flat in the step count for the scan and fori paths (slow; ticks=4 as calibrated)."""
    cfg = replace(CFG, physics_ticks=4)  # original CFG ticks; S=2 keeps scan graph size flat in n_steps
    state = init_world(cfg, chem, canonical_brain, jax.random.PRNGKey(0))
    genomes = _genomes(canonical_brain, 2)

    def fori_fn(s, g, n):
        return run_steps(s, g, chem, canonical_brain, cfg, n)

    def make_scan(n_steps: int):
        """Return a jitted static rollout for one step count."""

        def scan_fn(s, g):
            return run_steps(s, g, chem, canonical_brain, cfg, n_steps)

        return scan_fn

    lower_fori, _total_fori = _compile_seconds(fori_fn, state, genomes, jnp.asarray(4, jnp.int32))
    lower_two, total_two = _compile_seconds(make_scan(2), state, genomes)
    lower_eight, total_eight = _compile_seconds(make_scan(8), state, genomes)
    assert lower_fori < 3.0
    assert lower_two < 3.0
    assert lower_eight < 3.0
    assert total_eight <= max(1.5 * total_two, total_two + 1.5)


def test_small_grid_one_step_finite_and_advances(chem, canonical_brain, canonical_step_world) -> None:
    """One canonical step advances step and tick and stays finite (the shared tiny grid is now 8x8x8)."""
    state = init_world(CFG, chem, canonical_brain, jax.random.PRNGKey(0))
    out, metrics = canonical_step_world(state, _genomes(canonical_brain, 2))
    assert float(out.step) == 1.0 and float(out.tick) == 1.0
    assert float(metrics["alive_count"]) == 2.0
    for leaf in jax.tree.leaves(out):
        arr = np.asarray(leaf)
        if arr.dtype.kind == "f":
            assert bool(np.all(np.isfinite(arr)))


def test_small_step_conserves_air_rock_water_counts(chem, canonical_brain, canonical_step_world) -> None:
    cells = initial_cells(CFG.grid, chem)
    material = np.array(cells.material)
    names = list(chem.names)
    rock, water = names.index("rock"), names.index("water")
    material[1, 2, 1] = rock
    material[2, 2, 2] = rock
    material[1, 3, 2] = water
    material[2, 3, 1] = water
    cells = cells.replace(material=jnp.asarray(material))
    state = init_world(CFG, chem, canonical_brain, jax.random.PRNGKey(0), cells=cells)
    state = state.replace(bodies=state.bodies.replace(alive=jnp.zeros((2,), dtype=jnp.bool_)))
    before = {name: int((material == idx).sum()) for idx, name in enumerate(names)}
    assert {name for name, count in before.items() if count} == {"air", "bedrock", "rock", "water"}
    out, _metrics = canonical_step_world(state, _genomes(canonical_brain, 2))
    after_material = np.asarray(out.cells.material)
    after = {name: int((after_material == idx).sum()) for idx, name in enumerate(names)}
    assert after == before


def test_reset_bodies_persists_cells_and_tick(chem, canonical_brain) -> None:
    """Reset keeps placed matter and tick and restores fresh bodies (`reset_bodies` is a once helper)."""
    state = init_world(CFG, chem, canonical_brain, jax.random.PRNGKey(0))
    material = np.array(state.cells.material)
    material[4, 4, 4] = chem.names.index("wood")
    cells = state.cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))
    dead = state.bodies.replace(
        alive=jnp.zeros((2,), dtype=jnp.bool_),
        energy=jnp.zeros((2,), dtype=jnp.float32),
        inv_has=jnp.ones((2, 1), dtype=jnp.bool_),
    )
    state2 = state.replace(cells=cells, bodies=dead, tick=jnp.int32(7), step=jnp.int32(3))
    spawn = np.asarray(state.bodies.pos)
    reset = reset_bodies(state2, CFG, chem, canonical_brain, jax.random.PRNGKey(1), spawn_pos=spawn)
    assert chem.names[int(reset.cells.material[4, 4, 4])] == "wood"
    np.testing.assert_array_equal(np.asarray(reset.cells.material), np.asarray(cells.material))
    assert bool(np.asarray(reset.bodies.alive).all())
    assert float(reset.bodies.energy[0]) == pytest.approx(CFG.body.initial_energy)
    assert not bool(np.asarray(reset.bodies.inv_has).any())
    np.testing.assert_array_equal(np.asarray(reset.bodies.pos), spawn)
    assert int(reset.tick) == 7 and int(reset.step) == 0


def test_vmapped_run_steps_matches_single_world(chem, canonical_brain, canonical_setup) -> None:
    """Vmapped run_steps with rate_start_tick=0 matches single-world run_steps (floats to 1e-5, rest exact)."""
    single_fn = jax.jit(lambda s, g: run_steps(s, g, chem, canonical_brain, CFG, 1))
    single_final, single_metrics = single_fn(canonical_setup["state0"], canonical_setup["genomes"])
    vmapped_fn = jax.jit(
        lambda s, g: jax.vmap(lambda ss, gg: run_steps(ss, gg, chem, canonical_brain, CFG, 1, rate_start_tick=0))(s, g)
    )
    vmapped_final, vmapped_metrics = vmapped_fn(canonical_setup["stacked_s"], canonical_setup["stacked_g"])
    slice0_final = jax.tree.map(lambda x: x[0], vmapped_final)
    pairs = list(
        zip(
            jax.tree.leaves(single_final) + [single_metrics],
            jax.tree.leaves(slice0_final) + [jax.tree.map(lambda x: x[0], vmapped_metrics)],
            strict=True,
        )
    )
    for one, two in pairs:
        for a_leaf, b_leaf in zip(jax.tree.leaves(one), jax.tree.leaves(two), strict=True):
            a_arr, b_arr = np.asarray(a_leaf), np.asarray(b_leaf)
            if np.issubdtype(a_arr.dtype, np.floating):
                np.testing.assert_allclose(a_arr, b_arr, rtol=1e-5, atol=1e-6)
            else:
                np.testing.assert_array_equal(a_arr, b_arr)


@native.reference()
def _static_pass_counts(chem, brain, cfg, steps: int, rate_start: int = 0, setup=None):
    """Return vmapped primitive counts: with-rate, fallback (no rate_start), all-passes."""
    key = (cfg.physics_ticks, cfg.use_pass_rates, steps, rate_start)
    if key in _PASS_COUNTS:
        return _PASS_COUNTS[key]
    if setup is None:
        setup = _jitted_setup(chem, brain, cfg)
    stacked_s, stacked_g = setup["stacked_bcast"], setup["stacked_g"]
    cfg_all = replace(cfg, use_pass_rates=False)
    period = rate_cycle_period(DEFAULT_PASS_RATES)
    super_steps = period // int(np.gcd(period, cfg.physics_ticks))

    def unrolled(s, g):
        cur = s
        for _ in range(steps):
            cur, metrics = step_world(cur, g, chem, brain, cfg_all)
        return cur, metrics

    def static_one(s, g):
        # Direct static call: `run_steps` gates S > 2 to the fallback.
        count = int(s.bodies.pos.shape[0])
        args = (s, g, chem, brain, cfg, steps, count, super_steps, period, cfg.physics_ticks, rate_start)
        return _run_steps_static_int(*args)

    with_rate = jax.vmap(static_one)
    plain = jax.vmap(lambda ss, gg: run_steps(ss, gg, chem, brain, cfg, steps))
    counts_with = _count_primitives(jax.make_jaxpr(with_rate)(stacked_s, stacked_g).jaxpr, {})
    counts_fallback = _count_primitives(jax.make_jaxpr(plain)(stacked_s, stacked_g).jaxpr, {})
    counts_all = _count_primitives(jax.make_jaxpr(jax.vmap(unrolled))(stacked_s, stacked_g).jaxpr, {})
    result = (counts_with, counts_fallback, counts_all)
    _PASS_COUNTS[key] = result
    return result


def test_vmapped_static_schedule_pass_counts(chem, canonical_brain, canonical_setup) -> None:
    """One vmapped static step at rate_start_tick=1: no conds, and rated passes are skipped (#86).

    Default sibling of the slow two-tick test below: support (`clz`) bodies match
    the all-passes program while the equation total is smaller, and the plain
    fallback path still traces with zero conds at this size.
    Smallest trace: n=1 at residue 1 (odd) skips every rate-2+
    pass (direct static call; `run_steps` gates S>2 to the fallback).
    """
    counts_with, counts_fallback, counts_all = _static_pass_counts(
        chem, canonical_brain, CFG, 1, rate_start=1, setup=canonical_setup
    )
    assert counts_with.get("cond", 0) == 0
    assert counts_fallback.get("cond", 0) == 0
    assert counts_with.get("clz", 0) == counts_all.get("clz", 0) > 0
    assert sum(counts_with.values()) < sum(counts_all.values())


@pytest.mark.slow
def test_vmapped_static_schedule_no_conds_and_skips_rated_passes(chem, canonical_brain) -> None:
    """Static schedule under vmap at 2 steps x 2 physics ticks: no conds, rated passes skipped (#86).

    Slow full-size version (2 steps at ticks=2 instead of 4
    unrolled steps at ticks=1, via the direct static call); fast
    sibling above covers the same asserts at ticks=1. Support (rate 1) runs on
    every tick in both programs, so `clz` counts match while totals differ.
    """
    counts_with, counts_fallback, counts_all = _static_pass_counts(
        chem, canonical_brain, replace(CFG, physics_ticks=2), 2
    )
    assert counts_with.get("cond", 0) == 0
    assert counts_fallback.get("cond", 0) == 0
    assert counts_with.get("clz", 0) == counts_all.get("clz", 0) > 0
    assert sum(counts_with.values()) < sum(counts_all.values())
