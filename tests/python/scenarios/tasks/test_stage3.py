"""Tests for the ADR 0013 Stage 3 rotated depth task, rollout, and stage helpers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, matter_brain_config
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.scripted import ChainAgent
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.evaluation.stage3 import Stage3Evaluator
from evolutionary_neural_networks.scenarios.stage_common import (
    capacity_metrics,
    eval_keys,
    grouped,
    random_population,
    single_grouped,
)
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells, make_stage3_rollout, stage3_flags

GRID = Config(12, 8, 12)
# Height 6 puts the y=3 scenario row in the interior, below the top shell.
TINY_GRID = Config(4, 6, 4)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog()


class _NoopBrain:
    """Stub brain that never moves and never interacts."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        return BrainAction(logits=jnp.zeros((13,), jnp.float32)), carry


def _soil_water_adjacency(material: np.ndarray, chem: Chemistry) -> int:
    soil = material == chem.names.index("soil")
    water = material == chem.names.index("water")
    total = 0
    for axis in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(0, -1)
        hi[axis] = slice(1, None)
        total += int((soil[tuple(lo)] & water[tuple(hi)]).sum())
        total += int((water[tuple(lo)] & soil[tuple(hi)]).sum())
    return total


@pytest.mark.parametrize("seed", [11, 14, 25, 26])
def test_build_stage3_cells_all_sides_sealed_and_deterministic(chem: Chemistry, seed: int) -> None:
    counts = []
    for side in range(4):
        cells, spawn, meta = build_stage3_cells(GRID, chem, seed=seed, side=side)
        again, again_spawn, again_meta = build_stage3_cells(GRID, chem, seed=seed, side=side)
        material = np.asarray(cells.material)
        np.testing.assert_array_equal(material, np.asarray(again.material))
        np.testing.assert_array_equal(spawn, again_spawn)
        np.testing.assert_array_equal(meta["berm_mask"], again_meta["berm_mask"])
        assert meta["side"] == side
        assert _soil_water_adjacency(material, chem) == 0
        berm = meta["berm"]
        clay = chem.names.index("clay")
        rock = chem.names.index("rock")
        assert np.all(material[berm[:, 0], berm[:, 1], berm[:, 2]] == clay)
        assert np.all(material[berm[:, 0], berm[:, 1] + 1, berm[:, 2]] == rock)
        assert np.all(meta["berm_mask"][berm[:, 0], berm[:, 2]])
        assert int((material == chem.names.index("seed")).sum()) == 1
        air = chem.names.index("air")
        assert all(int(material[tuple(pos)]) == air for pos in spawn)
        for x, _, z in [*spawn, *np.argwhere(material == chem.names.index("seed"))]:
            assert material[x, 2, z] == chem.names.index("soil")
        assert all(bool(meta["terrace_mask"][pos[0], pos[2]]) for pos in spawn)
        water = np.argwhere(material == chem.names.index("water"))
        if side == 0:
            assert water[:, 0].mean() < berm[:, 0].mean()
        elif side == 1:
            assert water[:, 0].mean() > berm[:, 0].mean()
        elif side == 2:
            assert water[:, 2].mean() < berm[:, 2].mean()
        else:
            assert water[:, 2].mean() > berm[:, 2].mean()
        counts.append((len(water), int(meta["berm_mask"].sum()), int(meta["terrace_mask"].sum())))
    assert len(set(counts)) == 1


def _tiny_flag_states(chem: Chemistry, brain: _NoopBrain):
    """Return dug/intact tiny worlds plus batched berm and terrace masks.

    The grid is 4 by 6 by 4, so the berm cell (2, 3, 2) and the terrace cell (1, 3, 1) are interior (the top shell is
    y = 5). The whole y = 2 layer and every other y = 3 cell are rock, so the intact berm clay has no air diagonally
    below to slide into and the terrace water cannot spread; both stay put while the rollout latches the flags. The
    body spawns at y = 4.
    """
    cfg = WorldConfig(grid=TINY_GRID, max_agents=1, physics_ticks=1)
    berm_mask = np.zeros((4, 4), dtype=bool)
    berm_mask[2, 2] = True
    terrace_mask = np.zeros((4, 4), dtype=bool)
    terrace_mask[1, 1] = True

    @jax.jit
    def make_state(mat, spawn):
        base = initial_cells(TINY_GRID, chem)
        temp = chem.start_temp[mat].astype(jnp.bfloat16)
        cells = base.replace(material=mat, temp=temp)
        return init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)

    states_list = []
    for dug in (True, False):
        base = initial_cells(TINY_GRID, chem)
        material = np.array(base.material)
        rock = chem.names.index("rock")
        material[:, 2, :] = rock
        material[:, 3, :] = rock
        material[2, 3, 2] = chem.names.index("air" if dug else "clay")
        material[1, 3, 1] = chem.names.index("water" if dug else "air")
        spawn = np.asarray([[2, 4, 1]], dtype=np.int32)
        states_list.append(make_state(jnp.asarray(material, jnp.uint8), jnp.asarray(spawn, jnp.int32)))
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)
    masks = tuple(jnp.stack([mask, mask]) for mask in (berm_mask, terrace_mask))
    return cfg, states, *masks


def test_passive_open_berm_and_water_earn_no_credit(chem):
    brain = _NoopBrain()
    cfg, states, berm, terrace = _tiny_flag_states(chem, brain)
    out = make_stage3_rollout(chem, brain, cfg, steps=1)(states, jnp.zeros((2, 1)), berm, terrace)
    assert not np.asarray(out[2:]).any()


class _Script:
    """Dig forward, place the carried seed on the right, then wait."""

    def initialize_carry(self, key, obs=None):
        return jnp.int32(0)

    def apply(self, params, carry, obs):
        return BrainAction(logits=params[carry]), carry + 1


@pytest.fixture(scope="module")
def scripted_flags(chem):
    """Use the real action resolver with deterministic flood and sprout times."""
    from evolutionary_neural_networks.scenarios.tasks import stage3

    grid = Config(6, 6, 6)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=1)
    brain = _Script()
    cells = initial_cells(grid, chem)
    rock, clay, water, seed, plant, air = (
        chem.names.index(n) for n in ("rock", "clay", "water", "seed", "plant", "air")
    )
    mat = cells.material.at[:, 2, :].set(rock).at[3, 3, 2].set(clay).at[1, 3, 2].set(clay).at[4, 3, 2].set(water)
    state = init_world(
        cfg, chem, brain, jax.random.PRNGKey(12), spawn_pos=np.array([[2, 3, 2]]), cells=cells.replace(material=mat)
    )
    bodies = state.bodies
    state = state.replace(
        bodies=bodies.replace(inv_has=bodies.inv_has.at[0, 0].set(True), inv_mat=bodies.inv_mat.at[0, 0].set(seed))
    )
    states = jax.tree.map(lambda x: jnp.stack([x] * 4), state)
    scripts = np.zeros((4, 1, 5, 13), np.float32)
    scripts[1:, 0, :3, 11] = 1
    scripts[1:, 0, 3, [5, 10]] = 1
    berm = np.zeros((4, 6, 6), bool)
    berm[:, 3, 2] = True
    berm[1, 3, 2] = False
    berm[1, 1, 2] = True
    terrace = np.zeros_like(berm)
    terrace[:, 3, 3] = True
    terrace[:, 2, 3] = True
    terrace[3, 2, 3] = False

    advance = stage3.step_world

    def scripted_step(state, *args, **kwargs):
        after, metrics = advance(state, *args, **kwargs)
        cells, tick = after.cells, state.tick
        row = cells.material.at[1, 3, 2].set(air).at[3, 3, 2].set(air)
        row = row.at[4, 3, 2].set(air).at[3, 3, 3].set(water)
        row = row.at[2, 3, 3].set(jnp.where(tick == 4, plant, row[2, 3, 3]))
        changed = cells.replace(material=jnp.where(tick >= 2, row, cells.material))
        return after.replace(cells=changed), metrics

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage3, "step_world", scripted_step)
        out = make_stage3_rollout(chem, brain, cfg, 5)(states, scripts, berm, terrace)
        return np.asarray(out[2:]).T


def test_passive_collapse_flood_and_growth(scripted_flags):
    assert not scripted_flags[0].any()


def test_successful_dig_elsewhere_and_passive_collapse(scripted_flags):
    assert not scripted_flags[1].any()


def test_scripted_dig_flood_placement_and_later_sprout(scripted_flags):
    assert scripted_flags[2].all()
    np.testing.assert_array_equal(scripted_flags[3], [True, True, False, False, False, False])


def _cells(chem, material, age=0):
    """Return cells with the given materials and one age everywhere."""
    base = initial_cells(TINY_GRID, chem)
    return base.replace(material=material, age=jnp.full_like(base.age, age))


def test_flood_requires_water_to_cross_the_open_berm(chem):
    cells, _, meta = build_stage3_cells(GRID, chem, seed=11, side=0)
    x, _, z = meta["berm"][2]
    before = cells.replace(material=cells.material.at[x, 3, z].set(chem.names.index("water")))
    events = tuple(jnp.array([v]) for v in (False, False, 0, 0, 0, 0, 0))
    progress = (True, False, False, False, False)

    def flooded(material, start=before):
        after = before.replace(material=material)
        return stage3_flags(start, after, chem, meta["berm_mask"], meta["terrace_mask"], events, progress)[1]

    water, air, clay, vapor = (chem.names.index(name) for name in ("water", "air", "clay", "vapor"))
    nearby = before.material.at[x + 1, 3, z].set(water)
    downstream = before.material.at[x + 2, 3, z].set(water)
    overhead = before.replace(material=before.material.at[x - 1, 5, z].set(vapor))
    assert not flooded(nearby)
    assert not flooded(nearby, overhead)
    assert not flooded(downstream)
    assert not flooded(nearby.at[x, 3, z].set(clay))
    assert not flooded(nearby.at[x, 3, z].set(air).at[x - 1, 5, z].set(vapor))
    assert flooded(nearby.at[x, 3, z].set(air))
    assert flooded(downstream.at[x, 3, z].set(air))


def test_placement_order_material_and_cell_identity(chem):
    seed, plant, water, clay = (chem.names.index(n) for n in ("seed", "plant", "water", "clay"))
    berm = jnp.zeros((4, 4), bool).at[1, 2].set(True)
    empty = jnp.full((4, 6, 4), chem.names.index("air"), jnp.uint8)
    upstream = empty.at[1, 3, 2].set(water)
    wet = empty.at[1, 3, 1].set(water)
    seeded = wet.at[2, 3, 2].set(seed)
    initial = (True, False, False, False, False)

    def advance(progress, before, after, material=seed, place=True, height=3):
        events = tuple(jnp.array([v]) for v in (False, place, 2, height, 2, 0, material))
        return stage3_flags(_cells(chem, before), _cells(chem, after), chem, berm, ~berm, events, progress)

    flood = advance(initial, upstream, wet)
    assert flood[1] and not flood[2]
    assert not advance(flood, wet, seeded, clay)[2]
    assert not advance(flood, wet, seeded, height=4)[2]
    sprout = wet.at[2, 3, 2].set(plant)
    assert advance(flood, wet, sprout)[3]
    assert not advance(flood, wet, sprout, place=False)[3]
    assert not advance(flood, wet, sprout, material=clay)[3]
    assert not advance(flood, wet.at[1, 3, 2].set(seed), sprout)[3]
    assert not advance(flood, seeded, sprout, place=False)[3]
    placed = advance(flood, wet, seeded)
    assert placed[2] and not placed[3]
    assert not advance(placed, wet.at[1, 3, 2].set(seed), sprout)[3]
    assert not advance(placed, seeded, seeded.at[1, 3, 2].set(plant), place=False)[3]
    removed = advance(placed, seeded, wet, place=False)
    assert not advance(removed, seeded, seeded.at[2, 3, 2].set(plant), place=False)[3]


def test_checker_follows_a_placed_seed_that_moves(chem):
    """The one loose seed stays credited in any cell; a second seed or a younger seed makes the source unknown."""
    seed, plant, water = (chem.names.index(n) for n in ("seed", "plant", "water"))
    mask = jnp.ones((4, 4), bool)
    wet = jnp.zeros((4, 6, 4), jnp.uint8).at[1, 3, 1].set(water)
    placed = wet.at[2, 3, 2].set(seed)
    moved = wet.at[1, 4, 2].set(seed)
    sprout = wet.at[1, 3, 2].set(plant)
    second = placed.at[1, 3, 3].set(seed)

    def run(frames, ages=(0, 0, 0, 0, 0)):
        progress = (True, True, False, False, False)
        frames = [_cells(chem, frame, age) for frame, age in zip(frames, ages, strict=False)]
        for index, (before, after) in enumerate(zip(frames, frames[1:], strict=False)):
            events = tuple(jnp.array([v]) for v in (False, index == 0, 2, 3, 2, 0, seed))
            progress = stage3_flags(before, after, chem, mask, mask, events, progress)
        return bool(progress[3])

    assert run([wet, placed, moved, moved, sprout])
    assert not run([wet, placed, moved, wet, sprout])
    assert not run([wet, placed, moved, wet])
    assert not run([wet, placed, second, placed, sprout])
    other = wet.at[1, 3, 3].set(seed)
    assert not run([other, second, second, placed, sprout])
    assert not run([other, placed, moved, moved, sprout])
    assert run([wet, placed, moved, moved, sprout], ages=(0, 4, 8, 12, 0))
    assert not run([wet, placed, moved, other, sprout], ages=(0, 4, 8, 3, 0))
    old_plant = moved.at[3, 3, 3].set(plant)
    assert not run([wet, placed, old_plant, wet.at[3, 3, 2].set(plant)])


@pytest.mark.slow
def test_chain_agent_sprouts_on_the_placement_step(chem):
    """On evaluation world 30007 the seed becomes a plant in the four ticks of step 159."""
    cfg = WorldConfig(grid=Config(16, 10, 16), max_agents=1, physics_ticks=4)
    brain = ChainAgent()
    evaluator = Stage3Evaluator(chem, cfg, steps=159)
    result = evaluator.episode_worlds(
        brain, single_grouped(brain.default_params(), 1, 1), [(30007, 3, eval_keys(0, 8)[7])]
    )
    assert result["seed_placed"] == result["plant_sprouted"] == result["chain_verified"] == 1.0


def test_rollout_noop_agent_all_flags_false(chem: Chemistry) -> None:
    """Two steps exercise the event carry on the smallest real layout."""
    grid = Config(12, 6, 12)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=1)
    brain = _NoopBrain()
    cells, spawn, meta = build_stage3_cells(grid, chem, seed=30000, side=0)
    state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)
    states = jax.tree.map(lambda x: jnp.broadcast_to(x, (1,) + x.shape), state)
    berm_mask = jnp.broadcast_to(jnp.asarray(meta["berm_mask"]), (1,) + meta["berm_mask"].shape)
    terrace = jnp.broadcast_to(jnp.asarray(meta["terrace_mask"]), (1,) + meta["terrace_mask"].shape)
    rollout = make_stage3_rollout(chem, brain, cfg, steps=2)
    out = rollout(states, jnp.zeros((1, 1)), berm_mask, terrace)
    # `food` accumulates `metrics["food_eaten"]` = max(energy_after -
    # energy_before + expected_cost, 0) per step (`matter/world/step.py`).
    # The noop brain eats nothing, so a nonzero value is float32
    # cancellation at energy ~100, not a meal: one fruit nets 60
    # energy, so 1e-3 still fails on any real meal.
    assert float(np.asarray(out[0]).max()) < 1e-3
    for flags in out[2:]:
        assert not bool(np.asarray(flags).any())


@pytest.mark.slow
def test_rollout_noop_agent_all_flags_false_slow(chem: Chemistry) -> None:
    """Slow tier: six steps on the full 12 by 8 by 12 layout stay false.

    Fast sibling: `test_rollout_noop_agent_all_flags_false` above (two steps at the builder-minimum height).
    """
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)
    brain = _NoopBrain()
    cells, spawn, meta = build_stage3_cells(GRID, chem, seed=30000, side=0)
    state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)
    states = jax.tree.map(lambda x: jnp.broadcast_to(x, (1,) + x.shape), state)
    berm_mask = jnp.broadcast_to(jnp.asarray(meta["berm_mask"]), (1,) + meta["berm_mask"].shape)
    terrace = jnp.broadcast_to(jnp.asarray(meta["terrace_mask"]), (1,) + meta["terrace_mask"].shape)
    rollout = make_stage3_rollout(chem, brain, cfg, steps=6)
    out = rollout(states, jnp.zeros((1, 1)), berm_mask, terrace)
    assert float(np.asarray(out[0]).max()) == 0.0
    for flags in out[2:]:
        assert not bool(np.asarray(flags).any())


@pytest.mark.slow
def test_passive_growth_is_not_agent_verified_slow(chem: Chemistry) -> None:
    """An initially open berm and plant never verify a passive chain."""
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=4)
    brain = _NoopBrain()
    cells, spawn, meta = build_stage3_cells(GRID, chem, seed=30000, side=0)
    material = np.array(cells.material)
    berm = meta["berm"]
    mid = berm[len(berm) // 2]
    material[mid[0], mid[1], mid[2]] = chem.names.index("air")
    seed_cells = np.argwhere(material == chem.names.index("seed"))
    assert len(seed_cells) == 1
    material[tuple(seed_cells[0])] = chem.names.index("plant")
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    cells = cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)
    state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)
    states = jax.tree.map(lambda x: jnp.broadcast_to(x, (1,) + x.shape), state)
    berm_mask = jnp.broadcast_to(jnp.asarray(meta["berm_mask"]), (1,) + meta["berm_mask"].shape)
    terrace = jnp.broadcast_to(jnp.asarray(meta["terrace_mask"]), (1,) + meta["terrace_mask"].shape)
    rollout = make_stage3_rollout(chem, brain, cfg, steps=40)
    out = rollout(states, jnp.zeros((1, 1)), berm_mask, terrace)
    dug, water, growth, chain = (bool(np.asarray(out[i])[0]) for i in (2, 3, 4, 7))
    assert not (dug or water or growth or chain)


def test_stage_common_helpers() -> None:
    """Grouping and capacity metrics behave as documented."""
    brain_cfg = matter_brain_config(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=4, GROW_HORMONES=0)
    brain = GrowingBrain(brain_cfg)
    # random_population jits internally: one compile instead of the
    # eager compile storm the full 64-hidden brain used to force.
    pop = random_population(brain, 2, seed=5)
    metrics = capacity_metrics(pop, brain_cfg.hidden_max)
    assert set(metrics) == {"hidden_mean", "hidden_max", "hidden_near_cap_frac", "synapses_mean", "synapses_max"}
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["hidden_max"] >= metrics["hidden_mean"]
    toy = {"w": jnp.arange(24, dtype=jnp.float32)}
    assert grouped(toy, 3, 8)["w"].shape == (3, 8)
    assert single_grouped({"w": jnp.ones((6,))}, agents=2, groups=3)["w"].shape == (3, 2, 6)
