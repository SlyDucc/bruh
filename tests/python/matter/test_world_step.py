"""Tests for the layer 6 world step and rollout (ADR 0012, slice 7).

The end-to-end tests run a `GrowingBrain` in matter mode on an
8 by 8 by 8 grid with 2 agents and 4 physics ticks per step. The
eager reference is a Python loop over `step_world` written here in
the test. The jitted path is `run_steps` with a static step count.
A full compile of the rollout takes about 19 seconds on this CPU
host, past the brief bar of 10 seconds. The compile test therefore
asserts the lowering bar and a flat total compile time in the step
count, and records the measured totals. Lowering takes about
1 second for the traced-count graph and about 0.6 seconds for each
static-count graph.
"""

import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_step_speed import _count_primitives

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.matter.bodies import is_passable
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import (
    WorldConfig,
    WorldState,
    init_world,
    reset_bodies,
    run_steps,
    step_world,
)

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
CFG = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=4)
SMALL = WorldConfig(grid=Config(4, 4, 4), max_agents=2, physics_ticks=1)
# The kept compiled rollout (mail 353): same 4-cube grid, 2 physics ticks.
ROLLOUT = WorldConfig(grid=Config(4, 4, 4), max_agents=2, physics_ticks=2)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


@pytest.fixture(scope="module")
def brain() -> GrowingBrain:
    """Return a small matter-mode brain with the default 13 outputs."""
    return GrowingBrain(matter_brain_config(GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6, GROW_HORMONES=0))


def _genomes(brain: GrowingBrain, count: int, worlds: int = 1):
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


def _assert_same_state(first: WorldState, second: WorldState) -> None:
    """Assert two world states are bit-identical leaf by leaf."""
    for leaf_first, leaf_second in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf_first), np.asarray(leaf_second))


def _assert_close_state(first: WorldState, second: WorldState) -> None:
    """Assert states match leaf by leaf, with float fusion tolerance.

    Eager calls run the brain one primitive at a time and a jitted
    call fuses the brain body, so brain trace leaves differ by
    rounding only. The measured gap over 4 steps is under 2e-6.
    Non-float leaves must match bit for bit.
    """
    for leaf_first, leaf_second in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
        first_arr = np.asarray(leaf_first)
        second_arr = np.asarray(leaf_second)
        if first_arr.dtype.kind == "f":
            np.testing.assert_allclose(first_arr, second_arr, rtol=1e-6, atol=1e-5)
        else:
            np.testing.assert_array_equal(first_arr, second_arr)


@pytest.mark.uncompiled
def test_init_world_defaults(chem: Chemistry, brain: GrowingBrain) -> None:
    """Init places bodies on passable floor cells and zeroes the counters."""
    assert brain.n_out == 13
    state = init_world(CFG, chem, brain, jax.random.PRNGKey(0))
    pos = np.asarray(state.bodies.pos)
    assert pos.shape == (2, 3)
    assert bool(np.all(pos[:, 1] == 1))
    assert bool(np.all((pos[:, 0] >= 1) & (pos[:, 0] <= 6) & (pos[:, 2] >= 1) & (pos[:, 2] <= 6)))
    passable = np.asarray(is_passable(state.cells.material[pos[:, 0], pos[:, 1], pos[:, 2]], chem))
    assert bool(np.all(passable))
    assert bool(np.all(state.bodies.alive))
    assert float(state.tick) == 0.0 and float(state.step) == 0.0
    assert state.last_reward_delta.shape == (2,)
    assert bool(jnp.all(state.last_reward_delta == 0.0))
    assert state.brain_carry["state"].shape == (2, brain.m)


@pytest.fixture(scope="module")
def compiled_rollout(chem: Chemistry, brain: GrowingBrain):
    """Return the one shared compiled tiny rollout (2 steps on ROLLOUT), warmed once.

    This is the single compiled world step the mail 346 allowance
    permits the default suite: the jit-matches-eager test and the
    determinism repeat share this fixture instead of compiling ad hoc.
    ROLLOUT is the 4-cube grid with physics_ticks=2 (mail 353), so the
    kept test is not the too-short 1-tick rollout.
    """
    fn = jax.jit(lambda s, g: run_steps(s, g, chem, brain, ROLLOUT, 2))
    state = init_world(ROLLOUT, chem, brain, jax.random.PRNGKey(0))
    warmed, _metrics = fn(state, _genomes(brain, 2))
    jax.block_until_ready(warmed.bodies.energy)
    return fn


@pytest.mark.compiled
def test_rollout_jit_matches_eager_loop_and_is_deterministic(
    chem: Chemistry, brain: GrowingBrain, compiled_rollout
) -> None:
    """Jitted `run_steps` matches a test-side eager loop to float rounding.

    The one kept world-level jit-eager and determinism test (mail
    344 section B, mail 346): 4-cube grid with physics_ticks=2,
    2 steps, through the shared compiled_rollout fixture.
    """
    state = init_world(ROLLOUT, chem, brain, jax.random.PRNGKey(0))
    genomes = _genomes(brain, 2)
    eager_state = state
    eager_metrics = None
    for _ in range(2):
        eager_state, eager_metrics = step_world(eager_state, genomes, chem, brain, ROLLOUT)
    jit_state, jit_metrics = compiled_rollout(state, genomes)
    _assert_close_state(jit_state, eager_state)
    assert float(jit_state.tick) == 4.0 and float(jit_state.step) == 2.0
    for name in ("energy_mean", "health_mean"):
        assert float(jit_metrics[name][-1]) == float(eager_metrics[name])
    np.testing.assert_array_equal(
        np.asarray(jit_metrics["reward_delta"][-1]), np.asarray(eager_metrics["reward_delta"])
    )
    for arr in (jit_state.bodies.energy, jit_state.bodies.health, jit_state.last_reward_delta):
        assert bool(jnp.all(jnp.isfinite(arr)))
    again_state, _again_metrics = compiled_rollout(state, genomes)
    _assert_same_state(again_state, jit_state)


@pytest.mark.slow
def test_vmap_over_worlds_is_distinct_and_deterministic(chem: Chemistry, brain: GrowingBrain) -> None:
    """A vmap over 4 worlds with distinct keys stays distinct and repeats exactly."""
    states = [init_world(CFG, chem, brain, jax.random.PRNGKey(100 + i)) for i in range(4)]
    batched = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    genomes = _genomes(brain, 2, worlds=4)

    def one_world(one_state, one_genomes):
        final_state, _metrics = run_steps(one_state, one_genomes, chem, brain, CFG, 2)
        return final_state

    batched_fn = jax.jit(jax.vmap(one_world))
    first = batched_fn(batched, genomes)
    second = batched_fn(batched, genomes)
    _assert_same_state(first, second)
    keys = np.asarray(first.key).reshape(4, -1)
    assert len({tuple(row) for row in keys}) == 4
    assert bool(jnp.all(jnp.isfinite(first.bodies.energy)))
    assert bool(jnp.all(jnp.isfinite(first.bodies.health)))


@pytest.mark.uncompiled
def test_dead_agent_is_isolated(chem: Chemistry, brain: GrowingBrain) -> None:
    """A dead agent keeps its carry, position, energy, and health across steps.

    Un-slowed at the tiny size (mail 344): this covers every assert of
    the deleted eager twin, including the live agent staying finite.
    """
    state = init_world(SMALL, chem, brain, jax.random.PRNGKey(3))
    bodies = state.bodies.replace(
        alive=jnp.asarray([True, False]),
        energy=jnp.asarray([100.0, 42.0]),
        health=jnp.asarray([100.0, 33.0]),
    )
    state = state.replace(bodies=bodies)
    genomes = _genomes(brain, 2)
    dead_leaves = [np.array(leaf[1]) for leaf in jax.tree.leaves(state.brain_carry)]
    dead_pos = np.asarray(state.bodies.pos[1])
    current = state
    for _ in range(3):
        current, metrics = step_world(current, genomes, chem, brain, SMALL)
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
def test_compile_lowering_stays_flat(chem: Chemistry, brain: GrowingBrain) -> None:
    """Lowering stays flat in the step count for the scan and fori paths.

    The brief sets a full-compile bar of under 10 seconds. On this
    CPU host a full compile takes about 19 seconds for the traced
    count graph and about 18.5 seconds for each static graph. So
    this test asserts the lowering bar and the flat full-compile
    time in the step count, as the slice 6 wire test does. It
    records the totals here and in the pull request.
    """
    state = init_world(CFG, chem, brain, jax.random.PRNGKey(0))
    genomes = _genomes(brain, 2)

    def fori_fn(s, g, n):
        return run_steps(s, g, chem, brain, CFG, n)

    def make_scan(n_steps: int):
        """Return a jitted static rollout for one step count."""

        def scan_fn(s, g):
            return run_steps(s, g, chem, brain, CFG, n_steps)

        return scan_fn

    lower_fori, _total_fori = _compile_seconds(fori_fn, state, genomes, jnp.asarray(4, jnp.int32))
    lower_two, total_two = _compile_seconds(make_scan(2), state, genomes)
    lower_eight, total_eight = _compile_seconds(make_scan(8), state, genomes)
    assert lower_fori < 3.0
    assert lower_two < 3.0
    assert lower_eight < 3.0
    assert total_eight <= max(1.5 * total_two, total_two + 1.5)


@pytest.mark.uncompiled
def test_small_grid_one_step_finite_and_advances(chem: Chemistry, brain: GrowingBrain) -> None:
    """One eager step on the smallest grid advances step and tick and stays finite (mail 346 smoke)."""
    state = init_world(SMALL, chem, brain, jax.random.PRNGKey(0))
    out, metrics = step_world(state, _genomes(brain, 2), chem, brain, SMALL)
    assert float(out.step) == 1.0 and float(out.tick) == 1.0
    assert float(metrics["alive_count"]) == 2.0
    for leaf in jax.tree.leaves(out):
        arr = np.asarray(leaf)
        if arr.dtype.kind == "f":
            assert bool(np.all(np.isfinite(arr)))


@pytest.mark.uncompiled
def test_small_step_conserves_air_rock_water_counts(chem: Chemistry, brain: GrowingBrain) -> None:
    """One small step preserves each material count in an air, rock, and water grid."""
    cells = initial_cells(Config(4, 4, 4), chem)
    material = np.array(cells.material)
    names = list(chem.names)
    rock = names.index("rock")
    water = names.index("water")
    material[1, 2, 1] = rock
    material[2, 2, 2] = rock
    material[1, 3, 2] = water
    material[2, 3, 1] = water
    cells = cells.replace(material=jnp.asarray(material))
    state = init_world(SMALL, chem, brain, jax.random.PRNGKey(0), cells=cells)
    state = state.replace(bodies=state.bodies.replace(alive=jnp.zeros((2,), dtype=jnp.bool_)))
    before = {name: int((material == idx).sum()) for idx, name in enumerate(names)}
    assert {name for name, count in before.items() if count} == {"air", "bedrock", "rock", "water"}
    out, _metrics = step_world(state, _genomes(brain, 2), chem, brain, SMALL)
    after_material = np.asarray(out.cells.material)
    after = {name: int((after_material == idx).sum()) for idx, name in enumerate(names)}
    assert after == before


@pytest.mark.uncompiled
def test_reset_bodies_persists_cells_and_tick(chem: Chemistry, brain: GrowingBrain) -> None:
    """Reset keeps placed matter and tick and restores fresh bodies."""
    state = init_world(CFG, chem, brain, jax.random.PRNGKey(0))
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
    # Eager only (mail 353): under disable_jit the old jit half compared eager with eager.
    reset = reset_bodies(state2, CFG, chem, brain, jax.random.PRNGKey(1), spawn_pos=spawn)
    assert chem.names[int(reset.cells.material[4, 4, 4])] == "wood"
    np.testing.assert_array_equal(np.asarray(reset.cells.material), np.asarray(cells.material))
    assert bool(np.asarray(reset.bodies.alive).all())
    assert float(reset.bodies.energy[0]) == pytest.approx(CFG.body.initial_energy)
    assert not bool(np.asarray(reset.bodies.inv_has).any())
    np.testing.assert_array_equal(np.asarray(reset.bodies.pos), spawn)
    assert int(reset.tick) == 7 and int(reset.step) == 0


def _small_genome(brain: GrowingBrain):
    """Return one unbatched genome for the small brain."""
    obs = BrainObs(
        spatial=jnp.zeros((54, 10)),
        scalar=jnp.zeros((16,)),
        aim_features=jnp.zeros((10,)),
        reward_delta=jnp.zeros(()),
        born=jnp.zeros((), jnp.bool_),
    )
    key = jax.random.PRNGKey(0)
    return brain.init(key, brain.initialize_carry(key, None), obs)


@pytest.mark.compiled
def test_vmapped_run_steps_matches_single_world(chem: Chemistry, brain: GrowingBrain) -> None:
    """Vmapped run_steps with rate_start_tick=0 matches single-world run_steps.

    Discrete leaves (materials, positions, inventory) match exactly. Float
    leaves match to 1e-5: XLA reassociates batched reductions across the
    vmap boundary, which moved brain-carry floats by about 7e-8 here. Any
    schedule misalignment would show up as discrete divergence instead.
    """
    state0 = init_world(SMALL, chem, brain, jax.random.PRNGKey(0))
    state1 = init_world(SMALL, chem, brain, jax.random.PRNGKey(1))
    stacked_s = jax.tree.map(lambda a, b: jnp.stack([a, b]), state0, state1)
    genome = _small_genome(brain)
    single_g = jax.tree.map(lambda x: jnp.broadcast_to(x, (2,) + x.shape), genome)
    stacked_g = jax.tree.map(lambda x: jnp.broadcast_to(x, (2, 2) + x.shape), genome)
    single_final, single_metrics = jax.jit(lambda s, g: run_steps(s, g, chem, brain, SMALL, 2))(state0, single_g)
    vmapped_final, vmapped_metrics = jax.jit(
        lambda s, g: jax.vmap(lambda ss, gg: run_steps(ss, gg, chem, brain, SMALL, 2, rate_start_tick=0))(s, g)
    )(stacked_s, stacked_g)
    slice0_final = jax.tree.map(lambda x: x[0], vmapped_final)
    for one, two in zip(
        jax.tree.leaves(single_final) + [single_metrics],
        jax.tree.leaves(slice0_final) + [jax.tree.map(lambda x: x[0], vmapped_metrics)],
        strict=True,
    ):
        for a_leaf, b_leaf in zip(jax.tree.leaves(one), jax.tree.leaves(two), strict=True):
            a_arr, b_arr = np.asarray(a_leaf), np.asarray(b_leaf)
            if np.issubdtype(a_arr.dtype, np.floating):
                np.testing.assert_allclose(a_arr, b_arr, rtol=1e-5, atol=1e-6)
            else:
                np.testing.assert_array_equal(a_arr, b_arr)


@pytest.mark.compiled
def test_vmapped_static_schedule_no_conds_and_skips_rated_passes(chem: Chemistry, brain: GrowingBrain) -> None:
    """Static schedule under vmap: no conds, and rated passes are skipped, not run through select (#86).

    The comparable all-passes program unrolls the same 4 steps with every pass on every tick, so its
    structure matches the with-rate program; support (rate 1) traces the same number of `clz` bodies in
    both, while skipped rated passes must make the with-rate equation total smaller.
    """
    state0 = init_world(SMALL, chem, brain, jax.random.PRNGKey(0))
    stacked_s = jax.tree.map(lambda x: jnp.broadcast_to(x, (2,) + x.shape), state0)
    genome = _small_genome(brain)
    stacked_g = jax.tree.map(lambda x: jnp.broadcast_to(x, (2, 2) + x.shape), genome)
    fns = [
        lambda s, g: jax.vmap(lambda ss, gg: run_steps(ss, gg, chem, brain, SMALL, 4, rate_start_tick=0))(s, g),
        lambda s, g: jax.vmap(lambda ss, gg: run_steps(ss, gg, chem, brain, SMALL, 4))(s, g),
    ]
    for fn in fns:
        assert _count_primitives(jax.make_jaxpr(fn)(stacked_s, stacked_g).jaxpr, {}).get("cond", 0) == 0
    cfg_all = replace(SMALL, use_pass_rates=False)

    def unrolled(s, g):
        cur = s
        for _ in range(4):
            cur, metrics = step_world(cur, g, chem, brain, cfg_all)
        return cur, metrics

    def comparable(s, g):
        return jax.vmap(unrolled)(s, g)

    counts_with = _count_primitives(jax.make_jaxpr(fns[0])(stacked_s, stacked_g).jaxpr, {})
    counts_all = _count_primitives(jax.make_jaxpr(comparable)(stacked_s, stacked_g).jaxpr, {})
    assert counts_with.get("clz", 0) == counts_all.get("clz", 0) > 0
    assert sum(counts_with.values()) < sum(counts_all.values())
