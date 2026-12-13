"""Tests for the ADR 0013 Stage 3 rotated depth task, rollout, and stage helpers."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.stage3 import build_stage3_cells, make_stage3_rollout, stage3_flags
from evolutionary_neural_networks.scenarios.stage_common import (
    capacity_metrics,
    grouped,
    init_population_from_genome,
    random_population,
    single_grouped,
)

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GRID = Config(12, 8, 12)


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


def test_rollout_flags_turn_true_when_dug_and_flooded(chem: Chemistry) -> None:
    """Synthetic dug/flooded cells set the flags; intact cells keep them false.

    The false case replaces the deleted noop-rollout test (the
    all-sides layout test covers orientation). One tiny uncompiled
    2-step rollout checks the production flag wiring on a dug world
    and an intact second batch entry.
    """
    cells, spawn, meta = build_stage3_cells(GRID, chem, seed=30000, side=0)
    berm_mask = np.asarray(meta["berm_mask"])
    terrace_mask = np.asarray(meta["terrace_mask"])
    intact = np.array(cells.material)
    dug0, wet0, growth0, chain0, edible_raw = stage3_flags(
        intact, chem, berm_mask, terrace_mask, False, False, False, 0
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
    dug, wet, growth, chain, _edible = stage3_flags(
        dug_flooded, chem, berm_mask, terrace_mask, False, False, False, edible0
    )
    assert bool(dug) and bool(wet) and not bool(growth) and not bool(chain)
    grown = dug_flooded.copy()
    plant_at = tuple(int(v) for v in terrace_air[1])
    grown[plant_at[0], 3, plant_at[1]] = chem.names.index("plant")
    dug, wet, growth, chain, _edible = stage3_flags(grown, chem, berm_mask, terrace_mask, False, False, False, edible0)
    assert bool(dug) and bool(wet) and bool(growth) and bool(chain)
    cfg = WorldConfig(grid=GRID, max_agents=1, physics_ticks=1)
    brain = _NoopBrain()
    temp = chem.start_temp[jnp.asarray(dug_flooded, jnp.uint8)].astype(jnp.bfloat16)
    rollout_cells = cells.replace(material=jnp.asarray(dug_flooded, jnp.uint8), temp=temp)
    dug_state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=rollout_cells)
    intact_state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)
    states = jax.tree.map(lambda *xs: jnp.stack(xs), dug_state, intact_state)
    berm_b = jnp.broadcast_to(jnp.asarray(berm_mask), (2,) + berm_mask.shape)
    terrace_b = jnp.broadcast_to(jnp.asarray(terrace_mask), (2,) + terrace_mask.shape)
    rollout = make_stage3_rollout(chem, brain, cfg, steps=2)
    with jax.disable_jit():
        out = rollout(states, jnp.zeros((2, 1)), berm_b, terrace_b)
    assert bool(np.asarray(out[2])[0]) and bool(np.asarray(out[3])[0])
    assert float(np.asarray(out[0])[1]) == 0.0
    for flags in out[2:]:
        assert not bool(np.asarray(flags)[1])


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
    """Grouping, capacity metrics, and warm-start population behave as documented."""
    brain_cfg = matter_brain_config()
    brain = GrowingBrain(brain_cfg)
    with jax.disable_jit():
        pop = random_population(brain, 2, seed=5)
        metrics = capacity_metrics(pop, int(brain_cfg["GROW_HIDDEN_MAX"]))
        assert set(metrics) == {"hidden_mean", "hidden_max", "hidden_near_cap_frac", "synapses_mean", "synapses_max"}
        assert all(np.isfinite(v) for v in metrics.values())
        assert metrics["hidden_max"] >= metrics["hidden_mean"]
        toy = {"w": jnp.arange(24, dtype=jnp.float32)}
        assert grouped(toy, 3, 8)["w"].shape == (3, 8)
        assert single_grouped({"w": jnp.ones((6,))}, agents=2, groups=3)["w"].shape == (3, 2, 6)
        single = random_population(brain, 1, seed=9)
        single = jax.tree.map(lambda x: x[0], single)
        warmed = init_population_from_genome(single, 3, jax.random.PRNGKey(1), growing_mutator(brain_cfg), 0.05)
    for leaf, slot_zero in zip(jax.tree.leaves(warmed), jax.tree.leaves(single), strict=True):
        assert leaf.shape[0] == 3
        np.testing.assert_array_equal(np.asarray(leaf[0]), np.asarray(slot_zero))
