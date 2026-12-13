"""Tests for the Slice 9b water-retention dam task, rollout, and DamBuilder."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction, BrainObs
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.scripted import DamBuilder as ReexportedDamBuilder
from evolutionary_neural_networks.matter.scripted_build import DamBuilder, _breach_scores, _brick_scores
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.scenarios.building import build_building_cells, dam_standing, make_building_rollout

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GRID = Config(16, 10, 16)
SMOKE_GRID = Config(14, 8, 14)
BRICK = (165 / 255, 80 / 255, 60 / 255)
ROCK = (0.45, 0.45, 0.45)
AIR = (170 / 255, 200 / 255, 235 / 255)
# Height 6 puts the y=3 scenario row in the interior, below the top shell.
TINY_GRID = Config(4, 6, 4)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


class _NoopBrain:
    """Stub brain that never moves and never interacts."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        return BrainAction(logits=jnp.zeros((13,), jnp.float32)), carry


def _obs(cells: dict[int, tuple[tuple[float, float, float], float]] | None = None, fill: float = 0.0):
    """Build one observation of still air with the given near cells set."""
    spatial = np.zeros((54, 10), dtype=np.float32)
    spatial[:, :3] = AIR
    spatial[:, 3] = 1.0
    for index, (rgb, state) in (cells or {}).items():
        spatial[index] = (rgb[0], rgb[1], rgb[2], state, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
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
    """Every orientation has 36 water, 4 bricks, a sealed-sill breach, and a pit."""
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


def test_build_building_cells_deterministic_and_min_grid(chem: Chemistry) -> None:
    """Same seed rebuilds identical cells; the 14 by 8 by 14 grid works."""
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
    """Return plugged/open tiny worlds plus breach and garden masks.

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

    # Round-6 B: build the bare tiny world once in numpy (one eager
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
    garden_mask = np.zeros((4, 4), dtype=bool)
    return cfg, states, breach_mask, garden_mask


def test_rollout_dam_flags_follow_breach_cells(chem: Chemistry) -> None:
    """A brick-plugged breach stands; an open breach does not (noop brain).

    The dam predicate runs on the real plugged/open layout, then one
    jitted rollout step on a shared tiny grid checks the wiring: the
    eager 14-grid rollout cost 865 compiles, one tiny jit compile
    exercises the same production predicate and plumbing. Mail 386
    round-3 row: 7.4 s / 27 compiles (warm 3.2 s); the real layout
    was rebuilt identically inside the loop and `dam_standing` ran
    eager, so it now builds once (same seed and side), plugs a copy
    for the true case, and runs the predicate under one jit.
    Round-6 B (dam DESER, 21 compiles / 1.79 s warm): the tiny
    setup now builds one bare `initial_cells` in numpy and copies
    it per state instead of rebuilding eagerly per state; the
    jitted `make_state`, `standing_jit`, and rollout already share
    one compile each across both states.
    """
    brain = _NoopBrain()
    _cells, _spawn, meta = build_building_cells(SMOKE_GRID, chem, seed=9200, side=0)
    breach_mask_np = np.asarray(meta["breach_mask"])
    standing_jit = jax.jit(lambda mat, mask: dam_standing(mat, chem, mask))
    brick = chem.names.index("brick")
    open_material = np.array(_cells.material)
    for plugged in (True, False):
        material = open_material.copy()
        if plugged:
            for x, z in np.argwhere(breach_mask_np):
                material[x, 3, z] = brick
        standing = standing_jit(jnp.asarray(material, jnp.uint8), jnp.asarray(breach_mask_np))
        assert bool(standing) == plugged
    cfg, states, breach_mask, garden_mask = _tiny_dam_states(chem, brain)
    rollout = make_building_rollout(chem, brain, cfg, steps=1)
    masks = (jnp.stack([breach_mask, breach_mask]), jnp.stack([garden_mask, garden_mask]))
    food, _alive, placed, dam, _retained, verified = rollout(states, jnp.zeros((2, 1)), *masks)
    assert [bool(v) for v in np.asarray(dam)] == [True, False]
    assert not bool(np.asarray(verified)[1])
    # `food` accumulates `metrics["food_eaten"]` = max(energy_after -
    # energy_before + expected_cost, 0) per step (`matter/world.py`).
    # The noop brain eats nothing, so a nonzero value is float32
    # cancellation at energy ~100 (observed 1.55e-06), not a meal:
    # one fruit nets 60 energy, so 1e-3 still fails on any real meal.
    assert float(np.asarray(food).max()) < 1e-3
    assert not bool(np.asarray(placed).any())


def test_dam_builder_scores() -> None:
    """Brick and breach recognizers fire on their synthetic near cells."""
    brick_obs = _obs({22: (BRICK, 0.0)})
    near = brick_obs.spatial[:27]
    assert float(_brick_scores(near)[22]) > 0.15
    assert float(_brick_scores(_obs({22: (ROCK, 0.0)}).spatial[:27])[22]) < 0.0
    breach_obs = _obs({22: (AIR, 1.0), 19: (ROCK, 0.0)})
    assert float(_breach_scores(breach_obs.spatial[:27])[22]) > 0.5
    plain_obs = _obs({22: (AIR, 1.0), 19: (AIR, 1.0)})
    assert float(_breach_scores(plain_obs.spatial[:27])[22]) < 0.0


def test_dam_builder_phases() -> None:
    """Collect picks up bricks, seals at the breach, then harvests."""
    agent = DamBuilder()
    assert ReexportedDamBuilder is DamBuilder
    key = jax.random.PRNGKey(0)
    carry = agent.initialize_carry(key)
    action, _next = agent.apply(None, carry, _obs({22: (BRICK, 0.0)}))
    assert _interact_choice(action.logits) == 2
    _action, next_carry = agent.apply(None, carry, _obs({}, fill=0.5))
    assert int(next_carry["phase"]) == 1
    seal_carry = {**carry, "phase": jnp.int32(1), "timer": jnp.int32(5)}
    breach_obs = _obs({22: (AIR, 1.0), 19: (ROCK, 0.0)}, fill=0.5)
    action, _next = agent.apply(None, seal_carry, breach_obs)
    assert _interact_choice(action.logits) == 3
    _action, next_carry = agent.apply(None, seal_carry, _obs({}, fill=0.0))
    assert int(next_carry["phase"]) == 2


def test_breach_width_and_brick_count(chem: Chemistry) -> None:
    """Width 1 gives a one-cell breach; six bricks place six brick cells."""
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


@pytest.mark.slow
def test_single_breach_plug_keeps_water_out_of_pit(chem: Chemistry) -> None:
    """One plugged width-1 breach cell stops all drainage over 500 ticks."""
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=4)
    brain = _NoopBrain()
    water = chem.names.index("water")
    brick = chem.names.index("brick")
    states_list = []
    pit_masks = []
    for plugged in (True, False):
        cells, spawn, meta = build_building_cells(GRID, chem, seed=9400, side=0, breach_width=1)
        material = np.array(cells.material)
        if plugged:
            for x, z in np.argwhere(meta["breach_mask"]):
                material[x, 3, z] = brick
            cells = cells.replace(material=jnp.asarray(material, jnp.uint8))
        states_list.append(init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells))
        pit_masks.append(np.asarray(meta["pit_mask"]))
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)

    @jax.jit
    def run(world_states):
        def one(state):
            return run_steps(state, jnp.zeros((1,), jnp.float32), chem, brain, cfg, 125, rate_start_tick=0)[0]

        return jax.vmap(one)(world_states)

    finals = run(states)
    jax.block_until_ready(finals.cells.material)
    counts = []
    for i in range(2):
        mat = np.asarray(finals.cells.material)[i]
        counts.append(int(((mat[:, 1:4, :] == water) & pit_masks[i][:, None, :]).sum()))
    assert counts[0] == 0
    assert counts[1] > 0
