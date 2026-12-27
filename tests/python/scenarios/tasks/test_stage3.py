"""Tests for the ADR 0013 Stage 3 rotated depth task, rollout, and stage helpers."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, matter_brain_config
from evolutionary_neural_networks.scenarios.evaluation.stage3 import Stage3Evaluator
from evolutionary_neural_networks.scenarios.scripted import ChainAgent
from evolutionary_neural_networks.scenarios.stage_common import (
    capacity_metrics,
    eval_keys,
    grouped,
    random_population,
    single_grouped,
)
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells, make_stage3_rollout, stage3_flags
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.tensors import as_numpy, tree_stack, updated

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
        return BrainAction(logits=torch.zeros((13,), dtype=torch.float32)), carry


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

    base = initial_cells(TINY_GRID, chem)
    states_list = []
    for dug in (True, False):
        material = base.material.clone()
        material[:, 2:4, :] = chem.names.index("rock")
        material[2, 3, 2] = chem.names.index("air" if dug else "clay")
        material[1, 3, 1] = chem.names.index("water" if dug else "air")
        temp = chem.start_temp[material.long()].to(base.temp.dtype)
        cells = base.replace(material=material, temp=temp)
        spawn = torch.tensor([[2, 4, 1]], dtype=torch.int32)
        states_list.append(init_world(cfg, chem, brain, rng.key(0), spawn_pos=spawn, cells=cells))
    states = tree_stack(states_list)
    masks = tuple(torch.as_tensor(np.stack([mask, mask])) for mask in (berm_mask, terrace_mask))
    return cfg, states, *masks


def test_passive_open_berm_and_water_earn_no_credit(chem):
    brain = _NoopBrain()
    cfg, states, berm, terrace = _tiny_flag_states(chem, brain)
    out = make_stage3_rollout(chem, brain, cfg, steps=1)(states, torch.zeros((2, 1)), berm, terrace)
    assert not torch.stack(out[2:]).any()


class _Script:
    """Dig forward, place the carried seed on the right, then wait."""

    def initialize_carry(self, key, obs=None):
        return torch.tensor(0, dtype=torch.int32)

    def apply(self, params, carry, obs):
        return BrainAction(logits=params.index_select(0, carry.reshape(1)).squeeze(0)), carry + 1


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
    mat = cells.material.clone()
    mat[:, 2, :] = rock
    mat[[1, 3], 3, 2] = clay
    mat[4, 3, 2] = water
    state = init_world(
        cfg, chem, brain, rng.key(12), spawn_pos=np.array([[2, 3, 2]]), cells=cells.replace(material=mat)
    )
    bodies = state.bodies
    state = state.replace(
        bodies=bodies.replace(
            inv_has=updated(bodies.inv_has, (0, 0), True), inv_mat=updated(bodies.inv_mat, (0, 0), seed)
        )
    )
    states = tree_stack([state] * 4)
    scripts = torch.zeros((4, 1, 5, 13))
    scripts[1:, 0, :3, 11] = 1
    scripts[1:, 0, 3, [5, 10]] = 1
    berm = torch.zeros((4, 6, 6), dtype=torch.bool)
    berm[:, 3, 2] = True
    berm[1, 3, 2] = False
    berm[1, 1, 2] = True
    terrace = torch.zeros_like(berm)
    terrace[:, 3, 3] = True
    terrace[:, 2, 3] = True
    terrace[3, 2, 3] = False

    advance = stage3.step_world

    def scripted_step(state, *args, **kwargs):
        after, metrics = advance(state, *args, **kwargs)
        cells, tick = after.cells, state.tick
        row = cells.material.clone()
        row[:, [1, 3, 4], 3, 2] = air
        row[:, 3, 3, 3] = water
        row[:, 2, 3, 3] = torch.where(tick == 4, plant, row[:, 2, 3, 3])
        changed = cells.replace(material=torch.where(tick[:, None, None, None] >= 2, row, cells.material))
        return after.replace(cells=changed), metrics

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage3, "step_world", scripted_step)
        out = make_stage3_rollout(chem, brain, cfg, 5)(states, scripts, berm, terrace)
        return as_numpy(torch.stack(out[2:])).T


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
    return base.replace(material=material, age=torch.full_like(base.age, age))


def test_flood_requires_water_to_cross_the_open_berm(chem):
    cells, _, meta = build_stage3_cells(GRID, chem, seed=11, side=0)
    x, _, z = meta["berm"][2]
    before = cells.replace(material=updated(cells.material, (x, 3, z), chem.names.index("water")))
    events = tuple(torch.tensor([v]) for v in (False, False, 0, 0, 0, 0, 0))
    progress = (True, False, False, False, False)

    def flooded(material, start=before):
        after = before.replace(material=material)
        return stage3_flags(start, after, chem, meta["berm_mask"], meta["terrace_mask"], events, progress)[1]

    water, air, clay, vapor = (chem.names.index(name) for name in ("water", "air", "clay", "vapor"))
    nearby = updated(before.material, (x + 1, 3, z), water)
    downstream = updated(before.material, (x + 2, 3, z), water)
    overhead = before.replace(material=updated(before.material, (x - 1, 5, z), vapor))
    assert not flooded(nearby)
    assert not flooded(nearby, overhead)
    assert not flooded(downstream)
    assert not flooded(updated(nearby, (x, 3, z), clay))
    assert not flooded(updated(updated(nearby, (x, 3, z), air), (x - 1, 5, z), vapor))
    assert flooded(updated(nearby, (x, 3, z), air))
    assert flooded(updated(downstream, (x, 3, z), air))


def test_placement_order_material_and_cell_identity(chem):
    seed, plant, water, clay = (chem.names.index(n) for n in ("seed", "plant", "water", "clay"))
    berm = torch.zeros((4, 4), dtype=torch.bool)
    berm[1, 2] = True
    empty = torch.full((4, 6, 4), chem.names.index("air"), dtype=torch.uint8)
    upstream = updated(empty, (1, 3, 2), water)
    wet = updated(empty, (1, 3, 1), water)
    seeded = updated(wet, (2, 3, 2), seed)
    initial = (True, False, False, False, False)

    def advance(progress, before, after, material=seed, place=True, height=3):
        events = tuple(torch.tensor([v]) for v in (False, place, 2, height, 2, 0, material))
        return stage3_flags(_cells(chem, before), _cells(chem, after), chem, berm, ~berm, events, progress)

    flood = advance(initial, upstream, wet)
    assert flood[1] and not flood[2]
    assert not advance(flood, wet, seeded, clay)[2]
    assert not advance(flood, wet, seeded, height=4)[2]
    sprout = updated(wet, (2, 3, 2), plant)
    assert advance(flood, wet, sprout)[3]
    assert not advance(flood, wet, sprout, place=False)[3]
    assert not advance(flood, wet, sprout, material=clay)[3]
    assert not advance(flood, updated(wet, (1, 3, 2), seed), sprout)[3]
    assert not advance(flood, seeded, sprout, place=False)[3]
    placed = advance(flood, wet, seeded)
    assert placed[2] and not placed[3]
    assert not advance(placed, updated(wet, (1, 3, 2), seed), sprout)[3]
    assert not advance(placed, seeded, updated(seeded, (1, 3, 2), plant), place=False)[3]
    removed = advance(placed, seeded, wet, place=False)
    assert not advance(removed, seeded, updated(seeded, (2, 3, 2), plant), place=False)[3]


def test_checker_follows_a_placed_seed_that_moves(chem):
    """The one loose seed stays credited in any cell; a second seed or a younger seed makes the source unknown."""
    seed, plant, water = (chem.names.index(n) for n in ("seed", "plant", "water"))
    mask = torch.ones((4, 4), dtype=torch.bool)
    wet = torch.zeros((4, 6, 4), dtype=torch.uint8)
    wet[1, 3, 1] = water
    placed = updated(wet, (2, 3, 2), seed)
    moved = updated(wet, (1, 4, 2), seed)
    sprout = updated(wet, (1, 3, 2), plant)
    second = updated(placed, (1, 3, 3), seed)

    def run(frames, ages=(0, 0, 0, 0, 0)):
        progress = (True, True, False, False, False)
        frames = [_cells(chem, frame, age) for frame, age in zip(frames, ages, strict=False)]
        for index, (before, after) in enumerate(zip(frames, frames[1:], strict=False)):
            events = tuple(torch.tensor([v]) for v in (False, index == 0, 2, 3, 2, 0, seed))
            progress = stage3_flags(before, after, chem, mask, mask, events, progress)
        return bool(progress[3])

    assert run([wet, placed, moved, moved, sprout])
    assert not run([wet, placed, moved, wet, sprout])
    assert not run([wet, placed, moved, wet])
    assert not run([wet, placed, second, placed, sprout])
    other = updated(wet, (1, 3, 3), seed)
    assert not run([other, second, second, placed, sprout])
    assert not run([other, placed, moved, moved, sprout])
    assert run([wet, placed, moved, moved, sprout], ages=(0, 4, 8, 12, 0))
    assert not run([wet, placed, moved, other, sprout], ages=(0, 4, 8, 3, 0))
    old_plant = updated(moved, (3, 3, 3), plant)
    assert not run([wet, placed, old_plant, updated(wet, (3, 3, 2), plant)])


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
    state = init_world(cfg, chem, brain, rng.key(0), spawn_pos=spawn, cells=cells)
    states = tree_stack([state])
    berm_mask = torch.as_tensor(meta["berm_mask"])[None]
    terrace = torch.as_tensor(meta["terrace_mask"])[None]
    rollout = make_stage3_rollout(chem, brain, cfg, steps=2)
    out = rollout(states, torch.zeros((1, 1)), berm_mask, terrace)
    assert (out[0] == 0).all()
    assert not torch.stack(out[2:]).any()


@pytest.mark.slow
def test_rollout_noop_agent_all_flags_false_slow(chem: Chemistry) -> None:
    """Slow tier: six steps on the full 12 by 8 by 12 layout stay false.

    Fast sibling: `test_rollout_noop_agent_all_flags_false` above (two steps at the builder-minimum height).
    """
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)
    brain = _NoopBrain()
    cells, spawn, meta = build_stage3_cells(GRID, chem, seed=30000, side=0)
    state = init_world(cfg, chem, brain, rng.key(0), spawn_pos=spawn, cells=cells)
    states = tree_stack([state])
    berm_mask = torch.as_tensor(meta["berm_mask"])[None]
    terrace = torch.as_tensor(meta["terrace_mask"])[None]
    rollout = make_stage3_rollout(chem, brain, cfg, steps=6)
    out = rollout(states, torch.zeros((1, 1)), berm_mask, terrace)
    assert (out[0] == 0).all()
    assert not torch.stack(out[2:]).any()


@pytest.mark.slow
def test_passive_growth_is_not_agent_verified_slow(chem: Chemistry) -> None:
    """An initially open berm and plant never verify a passive chain."""
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=4)
    brain = _NoopBrain()
    cells, spawn, meta = build_stage3_cells(GRID, chem, seed=30000, side=0)
    material = as_numpy(cells.material).copy()
    berm = meta["berm"]
    mid = berm[len(berm) // 2]
    material[mid[0], mid[1], mid[2]] = chem.names.index("air")
    seed_cells = np.argwhere(material == chem.names.index("seed"))
    assert len(seed_cells) == 1
    material[tuple(seed_cells[0])] = chem.names.index("plant")
    temp = chem.start_temp[torch.as_tensor(material, dtype=torch.long)].to(torch.bfloat16)
    cells = cells.replace(material=torch.as_tensor(material, dtype=torch.uint8), temp=temp)
    state = init_world(cfg, chem, brain, rng.key(0), spawn_pos=spawn, cells=cells)
    states = tree_stack([state])
    berm_mask = torch.as_tensor(meta["berm_mask"])[None]
    terrace = torch.as_tensor(meta["terrace_mask"])[None]
    rollout = make_stage3_rollout(chem, brain, cfg, steps=40)
    out = rollout(states, torch.zeros((1, 1)), berm_mask, terrace)
    dug, water, growth, chain = (bool(np.asarray(out[i])[0]) for i in (2, 3, 4, 7))
    assert not (dug or water or growth or chain)


def test_stage_common_helpers() -> None:
    """Grouping and capacity metrics behave as documented."""
    brain_cfg = matter_brain_config(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=4, GROW_HORMONES=0)
    brain = GrowingBrain(brain_cfg)
    pop = random_population(brain, 2, seed=5)
    metrics = capacity_metrics(pop, brain_cfg.hidden_max)
    assert set(metrics) == {"hidden_mean", "hidden_max", "hidden_near_cap_frac", "synapses_mean", "synapses_max"}
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["hidden_max"] >= metrics["hidden_mean"]
    toy = {"w": torch.arange(24, dtype=torch.float32)}
    assert grouped(toy, 3, 8)["w"].shape == (3, 8)
    assert single_grouped({"w": torch.ones((6,))}, agents=2, groups=3)["w"].shape == (3, 2, 6)
