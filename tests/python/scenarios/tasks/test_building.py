"""Tests for the Slice 9b water-retention dam task, rollout, and DamBuilder."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import ndimage

from evolutionary_neural_networks.brains.io import BrainAction, BrainObs
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.scripted import DamBuilder as ReexportedDamBuilder
from evolutionary_neural_networks.matter.scripted.build import DamBuilder, _breach_scores
from evolutionary_neural_networks.matter.scripted.scoring import _brick_scores
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.scenarios.tasks.building import (
    build_building_cells,
    dam_standing,
    make_building_rollout,
)

GRID = Config(16, 10, 16)
SMOKE_GRID = Config(14, 8, 14)
BRICK = (165 / 255, 80 / 255, 60 / 255)
WATER = (0.157, 0.392, 0.863)
FRUIT = (0.9, 0.2, 0.2)
ROCK = (0.45, 0.45, 0.45)
AIR = (170 / 255, 200 / 255, 235 / 255)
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


def _obs(cells: dict[int, tuple[tuple[float, float, float], float] | None] | None = None, fill: float = 0.0):
    spatial = np.zeros((54, 10), dtype=np.float32)
    spatial[:, :3] = AIR
    spatial[:, 3] = 1.0
    for index, cell in (cells or {}).items():  # `None` hides a cell
        spatial[index] = 0.0 if cell is None else (*cell[0], cell[1], 0.7, 0.0, 0.0, 0.0, 0.0, 0.0)
    scalar = np.zeros((16,), dtype=np.float32)
    scalar[8] = fill
    scalar[15] = 1.0
    return BrainObs(
        spatial=jnp.asarray(spatial),
        scalar=jnp.asarray(scalar),
        aim_features=jnp.asarray(spatial[22]),
        reward_delta=jnp.float32(0.0),
        born=jnp.bool_(False),
    )


def _interact_choice(logits) -> int:
    """Return which interact choice wins the argmax over slots 7-12."""
    return int(np.argmax(np.asarray(logits)[7:13]))


def test_build_building_cells_layout_all_sides(chem: Chemistry) -> None:
    water = chem.names.index("water")
    brick = chem.names.index("brick")
    rock = chem.names.index("rock")
    air = chem.names.index("air")
    soil = chem.names.index("soil")
    for side in range(4):
        cells, spawn, meta = build_building_cells(GRID, chem, seed=9100 + side, side=side)
        material = np.array(cells.material)
        assert int((material == water).sum()) == 36
        assert int((material == brick).sum()) == 4
        assert int((material == chem.names.index("seed")).sum()) == 1
        breach = np.argwhere(meta["breach_mask"])
        assert len(breach) == 2
        for x, z in breach:
            assert material[x, 3, z] == air
            assert material[x, 2, z] == rock
            assert material[x, 4, z] == rock
        pit = np.argwhere(meta["pit_mask"])
        assert len(pit) > 0
        for x, z in pit[::17]:
            assert material[x, 1:4, z].tolist() == [air, air, air]
        garden = np.argwhere(meta["garden_soil_mask"])
        assert len(garden) >= 30
        for x, z in garden[::13]:
            assert material[x, 1:3, z].tolist() == [soil, soil]
        sx, sy, sz = (int(v) for v in spawn[0])
        assert sy == 3
        assert material[sx, 2, sz] == soil


def test_seed_and_bricks_lie_where_the_agent_can_reach_them(chem: Chemistry) -> None:
    rock, air, brick, seed = (chem.names.index(name) for name in ("rock", "air", "brick", "seed"))
    for world in range(24):
        cells, spawn, _meta = build_building_cells(GRID, chem, seed=world, side=0, n_bricks=9)
        material = np.array(cells.material)
        rooms, _count = ndimage.label(material[:, 3, :] != rock)
        items = np.argwhere((material[:, 3, :] == brick) | (material[:, 3, :] == seed))
        assert len(items) == 10
        for x, z in items:
            assert rooms[x, z] == rooms[spawn[0, 0], spawn[0, 2]]
            assert material[x, 4, z] == air


def test_build_building_cells_deterministic_and_min_grid(chem: Chemistry) -> None:
    cells_a, spawn_a, _meta_a = build_building_cells(SMOKE_GRID, chem, seed=42, side=2)
    cells_b, spawn_b, _meta_b = build_building_cells(SMOKE_GRID, chem, seed=42, side=2)
    assert np.array_equal(np.asarray(cells_a.material), np.asarray(cells_b.material))
    assert np.array_equal(np.asarray(spawn_a), np.asarray(spawn_b))
    with pytest.raises(ValueError, match="square"):
        build_building_cells(Config(14, 8, 16), chem, seed=1)
    with pytest.raises(ValueError, match="at least 14"):
        build_building_cells(Config(12, 8, 12), chem, seed=1)
    with pytest.raises(ValueError, match="side must be"):
        build_building_cells(SMOKE_GRID, chem, seed=1, side=4)


def _tiny_dam_states(chem: Chemistry, brain: _NoopBrain):
    """Return plugged/open tiny worlds plus breach and pit masks.

    The grid is 4 by 6 by 4, so the breach cell (2, 3, 2) is an
    interior cell (the top shell is y = 5), not a shell cell. It
    sits on rock at (2, 2, 2), so a brick plug is supported for
    the one rollout step.
    """
    cfg = WorldConfig(grid=TINY_GRID, max_agents=1, physics_ticks=1)
    breach_mask = np.zeros((4, 4), dtype=bool)
    breach_mask[2, 2] = True

    @jax.jit
    def make_state(mat, spawn):
        base = initial_cells(TINY_GRID, chem)
        temp = chem.start_temp[mat].astype(jnp.bfloat16)
        cells = base.replace(material=mat, temp=temp)
        return init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)

    # Build the bare tiny world once in numpy (one eager
    # `initial_cells` instead of two); `initial_cells` is deterministic,
    # so the per-state copies differ only at the placements below.
    base_material = np.array(initial_cells(TINY_GRID, chem).material)
    rock = chem.names.index("rock")
    brick = chem.names.index("brick")
    air = chem.names.index("air")
    states_list = []
    for plugged in (True, False):
        material = base_material.copy()
        material[2, 2, 2] = rock
        material[2, 3, 2] = brick if plugged else air
        spawn = np.asarray([[1, 2, 1]], dtype=np.int32)
        states_list.append(make_state(jnp.asarray(material, jnp.uint8), jnp.asarray(spawn, jnp.int32)))
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)
    pit_mask = np.zeros((4, 4), dtype=bool)
    return cfg, states, breach_mask, pit_mask


def test_rollout_dam_flags_follow_breach_cells(chem: Chemistry) -> None:
    """The dam stands only while bricks fill the whole breach (noop brain).

    The dam predicate runs under one jit on the real layout, built once, with 0, 1, and 2 bricks in a copy. One
    jitted rollout step on a shared tiny grid then checks that the rollout reports the same flags.
    """
    brain = _NoopBrain()
    _cells, _spawn, meta = build_building_cells(SMOKE_GRID, chem, seed=9200, side=0)
    breach_mask_np = np.asarray(meta["breach_mask"])
    standing_jit = jax.jit(lambda mat, mask: dam_standing(mat, chem, mask))
    brick = chem.names.index("brick")
    open_material = np.array(_cells.material)
    for bricks in range(3):
        material = open_material.copy()
        for x, z in np.argwhere(breach_mask_np)[:bricks]:
            material[x, 3, z] = brick
        standing = standing_jit(jnp.asarray(material, jnp.uint8), jnp.asarray(breach_mask_np))
        assert bool(standing) == (bricks == 2)
    cfg, states, breach_mask, pit_mask = _tiny_dam_states(chem, brain)
    rollout = make_building_rollout(chem, brain, cfg, steps=1)
    masks = (jnp.stack([breach_mask, breach_mask]), jnp.stack([pit_mask, pit_mask]))
    food, _alive, placed, dam, _retained, verified = rollout(states, jnp.zeros((2, 1)), *masks)
    assert [bool(v) for v in np.asarray(dam)] == [True, False]
    assert not bool(np.asarray(verified)[1])
    # `food` accumulates `metrics["food_eaten"]` = max(energy_after -
    # energy_before + expected_cost, 0) per step (`matter/world/step.py`).
    # The noop brain eats nothing, so a nonzero value is float32
    # cancellation at energy ~100 (observed 1.55e-06), not a meal:
    # one fruit nets 60 energy, so 1e-3 still fails on any real meal.
    assert float(np.asarray(food).max()) < 1e-3
    assert not bool(np.asarray(placed).any())


def test_dam_builder_scores() -> None:
    brick_obs = _obs({22: (BRICK, 0.0)})
    near = brick_obs.spatial[:27]
    assert float(_brick_scores(near)[22]) > 0.15
    assert float(_brick_scores(_obs({22: (ROCK, 0.0)}).spatial[:27])[22]) < 0.0


@pytest.mark.parametrize(
    ("cells", "scores"),
    [
        ({}, True),
        ({22: (WATER, 2 / 3)}, True),  # water in the breach moves on
        ({22: (BRICK, 0.0)}, False),  # shut
        ({25: (AIR, 1.0)}, False),  # open floor beside the breach
        ({19: (AIR, 1.0)}, False),  # the edge of the pit
        ({25: None}, False),  # hidden cells are not a wall
    ],
)
def test_breach_scores_need_a_wall_above_and_below(cells, scores) -> None:
    near = _obs({19: (ROCK, 0.0), 25: (ROCK, 0.0), **cells}).spatial[:27]
    assert np.flatnonzero(np.asarray(_breach_scores(near)) > 0.5).tolist() == ([22] if scores else [])


def test_dam_builder_phases() -> None:
    agent = DamBuilder()
    assert ReexportedDamBuilder is DamBuilder
    key = jax.random.PRNGKey(0)
    carry = agent.initialize_carry(key)
    action, _next = agent.apply(None, carry, _obs({22: (BRICK, 0.0)}))
    assert _interact_choice(action.logits) == 2
    breach = {19: (ROCK, 0.0), 25: (ROCK, 0.0)}
    action, next_carry = agent.apply(None, carry, _obs(breach, fill=0.25))
    assert _interact_choice(action.logits) == 3  # one brick goes in before the next is fetched
    action, next_carry = agent.apply(None, next_carry, _obs({22: (BRICK, 0.0), **breach}))
    assert _interact_choice(action.logits) != 2  # and stays in
    assert int(next_carry["phase"]) == 0
    _action, next_carry = agent.apply(None, {**next_carry, "fill": jnp.float32(0.25)}, _obs())
    assert int(next_carry["phase"]) == 2  # two bricks fill the breach
    for color, choice in ((FRUIT, 1), (BRICK, 0)):  # the harvest eats fruit, not loose bricks
        action, _next = agent.apply(None, next_carry, _obs({22: (color, 0.0)}))
        assert _interact_choice(action.logits) == choice
    _action, next_carry = agent.apply(None, carry, _obs({}, fill=0.5))
    assert int(next_carry["phase"]) == 1
    seal_carry = {**carry, "phase": jnp.int32(1), "timer": jnp.int32(5)}
    breach_obs = _obs(breach, fill=0.5)
    action, _next = agent.apply(None, seal_carry, breach_obs)
    assert _interact_choice(action.logits) == 3
    _action, next_carry = agent.apply(None, seal_carry, _obs({}, fill=0.0))
    assert int(next_carry["phase"]) == 2


def test_breach_width_and_brick_count(chem: Chemistry) -> None:
    brick = chem.names.index("brick")
    for width, expected in ((1, 1), (2, 2)):
        cells, _spawn, meta = build_building_cells(GRID, chem, seed=9300, side=0, breach_width=width, n_bricks=6)
        material = np.array(cells.material)
        assert int(meta["breach_mask"].sum()) == expected
        assert int((material == brick).sum()) == 6
        for x, z in np.argwhere(meta["breach_mask"]):
            assert material[x, 3, z] == chem.names.index("air")
            assert material[x, 2, z] == chem.names.index("rock")
    with pytest.raises(ValueError, match="breach_width"):
        build_building_cells(GRID, chem, seed=9300, side=0, breach_width=3)
    with pytest.raises(ValueError, match="n_bricks"):
        build_building_cells(GRID, chem, seed=9300, side=0, n_bricks=0)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("bricks", [9, 10, 12])
def test_every_breach_cell_opens_to_the_reservoir(chem, width, bricks):
    water, air, brick = (chem.names.index(name) for name in ("water", "air", "brick"))
    for grid in (SMOKE_GRID, GRID, Config(24, 10, 24)):
        for seed in (0, 1, 2, 3, 14, 15):
            cells, spawn, meta = build_building_cells(
                grid, chem, seed, side=seed % 4, breach_width=width, n_bricks=bricks
            )
            material = np.asarray(cells.material)
            row = material[:, 3, :]
            assert (row == brick).sum() == bricks
            assert meta["garden_soil_mask"][row == brick].all()
            assert (material[:, 2, :][row == brick] == chem.names.index("soil")).all()
            assert material[tuple(spawn[0])] == air
            breach = meta["breach_mask"]
            upstream = ~breach & ~meta["pit_mask"] & ((row == air) | (row == water))
            reached = ndimage.binary_propagation(row == water, mask=upstream)
            assert ndimage.binary_dilation(reached)[breach].all(), (grid, seed)


@pytest.mark.slow
@pytest.mark.parametrize("evaporation", [True, False])
def test_single_breach_plug_keeps_water_out_of_pit(chem: Chemistry, evaporation: bool) -> None:
    """Check the breach itself in normal weather and isolate drainage from rain in the dry run."""
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=4)
    brain = _NoopBrain()
    water = chem.names.index("water")
    brick = chem.names.index("brick")
    if not evaporation:
        chem = chem.replace(chance=chem.chance.at[water, chem.names.index("air")].set(0.0))
    cells, spawn, meta = build_building_cells(GRID, chem, seed=9400, side=0, breach_width=1)
    x, z = np.argwhere(meta["breach_mask"])[0]
    states_list = []
    for plugged in (True, False):
        start = cells.replace(material=cells.material.at[x, 3, z].set(brick)) if plugged else cells
        states_list.append(init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=start))
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)

    def run(state):
        def advance(cur, offset):
            nxt, _ = step_world(
                cur, jnp.zeros((1,), jnp.float32), chem, brain, cfg, rate_tick=offset * cfg.physics_ticks
            )
            return nxt, nxt.cells.material[x, 3, z] == water

        return jax.lax.scan(advance, state, jnp.arange(125))

    finals, flow = jax.jit(jax.vmap(run))(states)
    np.testing.assert_array_equal(np.asarray(flow).any(axis=1), [False, True])
    pit_water = (np.asarray(finals.cells.material)[:, :, 1:4, :] == water) & meta["pit_mask"][:, None, :]
    plugged, open_gate = pit_water.sum(axis=(1, 2, 3))
    assert open_gate > plugged
    if not evaporation:
        assert plugged == 0
