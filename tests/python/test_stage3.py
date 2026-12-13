"""Tests for the ADR 0013 Stage 3 rotated depth task, rollout, and stage helpers."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, matter_brain_config
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.stage3 import build_stage3_cells, make_stage3_rollout, stage3_flags
from evolutionary_neural_networks.scenarios.stage_common import (
    capacity_metrics,
    grouped,
    random_population,
    single_grouped,
)

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GRID = Config(12, 8, 12)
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


def _soil_water_adjacency(material: np.ndarray, chem: Chemistry) -> int:
    """Count face-adjacent soil-water pairs without wraparound."""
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


def test_build_stage3_cells_all_sides_sealed_and_deterministic(chem: Chemistry) -> None:
    """Every orientation seals soil from water, caps the berm, and rebuilds identically."""
    counts = []
    for side in range(4):
        cells, spawn, meta = build_stage3_cells(GRID, chem, seed=11, side=side)
        again, again_spawn, again_meta = build_stage3_cells(GRID, chem, seed=11, side=side)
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

    The grid is 4 by 6 by 4, so the berm cell (2, 3, 2) and the
    terrace cell (1, 3, 1) are interior cells (the top shell is
    y = 5), not shell cells. The whole y = 2 layer and every other
    y = 3 cell are rock, so the intact berm clay (powder) has no
    air diagonally below to slide into and the terrace water has
    no rock-free neighbour to spread into; both stay put for the
    rollout steps, which latch the flags. The body spawns at
    y = 4 on the rock at y = 3 below it.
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


def test_rollout_flags_turn_true_when_dug_and_flooded(chem: Chemistry) -> None:
    """Synthetic dug/flooded cells set the flags; intact cells keep them false.

    The intact layout keeps every flag false here; the real-layout
    noop rollout false case is restored as
    test_rollout_noop_agent_all_flags_false. One jitted 1-step
    rollout on a shared tiny grid checks the production flag wiring
    on a dug world and an intact second batch entry; the eager
    12-grid rollout cost 528 compiles. Mail 386 round-3 row:
    9.5 s / 3 compiles (warm 2.7 s); one step latches both flags
    because the rock layers trap the clay and water in place, and
    the three direct `stage3_flags` checks below run under one jit
    instead of eager ops on the real layout.
    """
    cells, _spawn, meta = build_stage3_cells(GRID, chem, seed=30000, side=0)
    berm_mask = np.asarray(meta["berm_mask"])
    terrace_mask = np.asarray(meta["terrace_mask"])
    intact = np.array(cells.material)

    flags_jit = jax.jit(
        lambda mat, berm_m, terr_m, prev: stage3_flags(mat, chem, berm_m, terr_m, False, False, False, prev)
    )
    dug0, wet0, growth0, chain0, edible_raw = flags_jit(
        jnp.asarray(intact, jnp.uint8), jnp.asarray(berm_mask), jnp.asarray(terrace_mask), jnp.int32(0)
    )
    edible0 = int(edible_raw)
    assert (bool(dug0), bool(wet0), bool(growth0), bool(chain0)) == (False, False, False, False)
    assert edible0 == 1
    air = chem.names.index("air")
    dug_flooded = intact.copy()
    berm = meta["berm"]
    mid = berm[len(berm) // 2]
    dug_flooded[mid[0], mid[1], mid[2]] = air
    terrace_air = np.argwhere(terrace_mask & (dug_flooded[:, 3, :] == air))
    water_at = tuple(int(v) for v in terrace_air[0])
    dug_flooded[water_at[0], 3, water_at[1]] = chem.names.index("water")
    dug, wet, growth, chain, _edible = flags_jit(
        jnp.asarray(dug_flooded, jnp.uint8), jnp.asarray(berm_mask), jnp.asarray(terrace_mask), jnp.int32(edible0)
    )
    assert bool(dug) and bool(wet) and not bool(growth) and not bool(chain)
    grown = dug_flooded.copy()
    plant_at = tuple(int(v) for v in terrace_air[1])
    grown[plant_at[0], 3, plant_at[1]] = chem.names.index("plant")
    dug, wet, growth, chain, _edible = flags_jit(
        jnp.asarray(grown, jnp.uint8), jnp.asarray(berm_mask), jnp.asarray(terrace_mask), jnp.int32(edible0)
    )
    assert bool(dug) and bool(wet) and bool(growth) and bool(chain)
    brain = _NoopBrain()
    cfg, states, berm_b, terrace_b = _tiny_flag_states(chem, brain)
    rollout = make_stage3_rollout(chem, brain, cfg, steps=1)
    out = rollout(states, jnp.zeros((2, 1)), berm_b, terrace_b)
    assert bool(np.asarray(out[2])[0]) and bool(np.asarray(out[3])[0])
    # out[0] is food with shape (worlds, agents): index world 1, agent 0.
    assert float(np.asarray(out[0])[1, 0]) == 0.0
    for flags in out[2:]:
        assert not bool(np.asarray(flags)[1])


def test_rollout_noop_agent_all_flags_false(chem: Chemistry) -> None:
    """One intact real-layout world verifies nothing under a noop brain.

    Restored trimmed from the deleted all-sides noop rollout: a
    single side-0 world on the real layout at the builder-minimum
    height (12 by 6 by 12), two steps, every rollout flag still
    false. Mail 386 round-3 row: 10.0 s / 3 compiles (warm 3.1 s,
    0.6 s compile) at 12 by 8 by 12 over six steps, so the time is
    execution per step on the large grid; the flags latch per step,
    so two steps on the intact layout keep the same false asserts
    and also run the `prev_ed`/`prev_sp`/`prev_pl`/`prev_inv`
    carry updates into the second step (a one-step serving never
    consumed them, mail 389 item 2). The six-step 12 by 8 by 12
    serving stays slow below.

    Round-6 B (noop EXEC 79%, 3.15 s warm): no further shrink is
    safe by reading the builder. `build_stage3_cells` raises for
    `size_y < 6` (and for width under 12), and its layout writes
    the `y = 3:5` water rows plus the `y = 4` berm cap, so height
    6 is the minimum even height keeping `y = 3` interior below
    the top shell; two steps is the minimum that feeds the
    `prev_*` carry into a second step. Grid and steps stay.
    """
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
    # energy_before + expected_cost, 0) per step (`matter/world.py`).
    # The noop brain eats nothing, so a nonzero value is float32
    # cancellation at energy ~100, not a meal: one fruit nets 60
    # energy, so 1e-3 still fails on any real meal.
    assert float(np.asarray(out[0]).max()) < 1e-3
    for flags in out[2:]:
        assert not bool(np.asarray(flags).any())


@pytest.mark.slow
def test_rollout_noop_agent_all_flags_false_slow(chem: Chemistry) -> None:
    """Slow tier: six steps on the full 12 by 8 by 12 layout stay false.

    Fast sibling: `test_rollout_noop_agent_all_flags_false` above
    (two steps at the builder-minimum height, same layout and
    false asserts; mail 386 round-3 row 10.0 s execution-bound).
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
def test_rollout_flags_turn_true_when_dug_and_flooded_slow(chem: Chemistry) -> None:
    """With one berm cell dug and a plant on the terrace, dug/water/growth verify."""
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
    assert dug and water and growth and chain


def test_stage_common_helpers() -> None:
    """Grouping and capacity metrics behave as documented.

    The warm-start slot-0 exactness check that used to live here was
    a duplicate of `test_stage2.py::test_init_population_from_genome_keeps_slot_zero_exact`
    (brief 372 section 4) and is dropped; tiny jitted brain below.
    """
    brain_cfg = matter_brain_config(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=4, GROW_HORMONES=0)
    brain = GrowingBrain(brain_cfg)
    # random_population jits internally: one compile instead of the
    # eager compile storm the full 64-hidden brain used to force.
    pop = random_population(brain, 2, seed=5)
    metrics = capacity_metrics(pop, int(brain_cfg["GROW_HIDDEN_MAX"]))
    assert set(metrics) == {"hidden_mean", "hidden_max", "hidden_near_cap_frac", "synapses_mean", "synapses_max"}
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["hidden_max"] >= metrics["hidden_mean"]
    toy = {"w": jnp.arange(24, dtype=jnp.float32)}
    assert grouped(toy, 3, 8)["w"].shape == (3, 8)
    assert single_grouped({"w": jnp.ones((6,))}, agents=2, groups=3)["w"].shape == (3, 2, 6)
