"""Tests for the Slice 8 task builders and evaluators.

Layout checks run fast on the built grids. The rollout smoke test
is marked slow because each jitted trace compile takes over ten
seconds on CPU; it checks shapes and determinism over two seeds
with short rollouts, plus the berm, terrace, and shift setups.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.scripted import AdaptiveForager, ChainAgent
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.ecosystem import material_id
from evolutionary_neural_networks.scenarios.scripted_tasks import (
    build_adaptation_task,
    build_depth_task,
    build_reachable_task,
    chain_parts,
    init_state,
    make_trace_fn,
    phase_chems,
)

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _count(cells, chem: Chemistry, name: str) -> int:
    """Count cells of one named material in a built grid."""
    return int((np.asarray(cells.material) == material_id(chem, name)).sum())


def test_reachable_task_layout(chem: Chemistry) -> None:
    """The sandbox holds every one-step target kind around an air spawn."""
    cells, spawn = build_reachable_task(Config(12, 10, 12), chem, 0)
    assert cells.material.shape == (12, 10, 12)
    assert spawn.shape == (1, 3)
    assert int(np.asarray(cells.material)[tuple(spawn[0])]) == material_id(chem, "air")
    for name in ("fruit", "plant", "seed", "sand", "soil", "clay", "ash", "water", "fire"):
        assert _count(cells, chem, name) > 0, name
    again, _spawn = build_reachable_task(Config(12, 10, 12), chem, 0)
    other, _spawn = build_reachable_task(Config(12, 10, 12), chem, 1)
    np.testing.assert_array_equal(np.asarray(cells.material), np.asarray(again.material))
    assert not np.array_equal(np.asarray(cells.material), np.asarray(other.material))


def test_depth_task_berm_terrace_setup(chem: Chemistry) -> None:
    """The berm is clay under a rock cap, water two deep west, one dry seed east."""
    cells, spawn, meta = build_depth_task(Config(16, 12, 16), chem, 0)
    material = np.asarray(cells.material)
    assert cells.material.shape == (16, 12, 16)
    assert int(material[tuple(spawn[0])]) == material_id(chem, "air")
    for bx, by, bz in meta["berm"]:
        assert int(material[bx, by, bz]) == material_id(chem, "clay")
        assert int(material[bx - 1, by, bz]) == material_id(chem, "water")
    zb0 = int(min(int(bz) for _bx, _by, bz in meta["berm"]))
    zb1 = int(max(int(bz) for _bx, _by, bz in meta["berm"]))
    water_id = material_id(chem, "water")
    assert (material[2:6, 3:5, zb0 : zb1 + 1] == water_id).all()
    assert (material[6, 4, zb0 : zb1 + 1] == material_id(chem, "rock")).all()
    assert (material[6, 1:3, zb0 : zb1 + 1] == material_id(chem, "rock")).all()
    assert _count(cells, chem, "seed") == 1
    x0, x1, z0, z1, y = meta["terrace"]
    terrace = material[x0:x1, y, z0:z1]
    assert not (terrace == water_id).any()
    assert (terrace == material_id(chem, "seed")).sum() == 1
    water = material == water_id
    pad = np.pad(water, 1)
    near_water = np.zeros_like(water)
    for dx in range(3):
        for dy in range(3):
            for dz in range(3):
                near_water |= pad[dx : dx + water.shape[0], dy : dy + water.shape[1], dz : dz + water.shape[2]]
    assert not ((material == material_id(chem, "soil")) & near_water).any()


def test_chain_parts_seed_placed_is_race_safe(chem: Chemistry) -> None:
    """A seed placed and sprouted in one step still credits the planting link."""
    cells, _spawn, meta = build_depth_task(Config(16, 12, 16), chem, 0)
    initial = np.asarray(cells.material)
    picked = initial.copy()
    picked[initial == material_id(chem, "seed")] = material_id(chem, "air")
    x0, x1, z0, z1, ty = (int(v) for v in meta["terrace"])
    air_cells = np.argwhere(picked[x0:x1, ty, z0:z1] == material_id(chem, "air"))
    px, pz = (int(v) for v in air_cells[0])
    placed = picked.copy()
    placed[x0 + px, ty, z0 + pz] = material_id(chem, "plant")
    hist = {"material": np.stack([picked, placed]), "inv_has": np.asarray([[True], [False]])}
    parts = chain_parts(hist, initial, meta, chem)
    assert parts["seed_placed"]
    assert parts["plant_sprouted"]


def test_depth_task_rejects_tiny_grid(chem: Chemistry) -> None:
    """The depth layout needs room for basin, berm, and terrace."""
    with pytest.raises(ValueError, match="depth task"):
        build_depth_task(Config(8, 6, 8), chem, 0)


def test_adaptation_task_and_phase_shift_setup(chem: Chemistry) -> None:
    """Both cues scatter on the floor and the phases swap only their values."""
    cells, spawn = build_adaptation_task(Config(16, 10, 16), chem, 0)
    material = np.asarray(cells.material)
    assert int(material[tuple(spawn[0])]) == material_id(chem, "air")
    assert _count(cells, chem, "fruit") >= 6
    assert _count(cells, chem, "seed") >= 6
    chem1, chem2 = phase_chems(chem)
    red = material_id(chem, "fruit")
    gold = material_id(chem, "seed")
    assert float(chem1.energy[red]) == 60.0 and float(chem1.toxicity[gold]) == 20.0
    assert float(chem2.energy[gold]) == 60.0 and float(chem2.toxicity[red]) == 20.0
    energy1 = np.asarray(chem1.energy)
    energy2 = np.asarray(chem2.energy)
    changed = set(np.nonzero(energy1 != energy2)[0].tolist())
    assert changed == {red, gold}
    np.testing.assert_array_equal(np.asarray(chem1.color), np.asarray(chem2.color))


@pytest.mark.slow
def test_rollout_smoke_shapes_and_determinism(chem: Chemistry) -> None:
    """Short jitted rollouts keep their shapes and repeat bit for bit."""
    depth_cfg = WorldConfig(grid=Config(12, 8, 12), max_agents=1, physics_ticks=2)
    chain = ChainAgent()
    trace = make_trace_fn(chain, depth_cfg, chem, 15, record=True)
    foods = []
    for _trial in range(2):
        cells, spawn, meta = build_depth_task(depth_cfg.grid, chem, 0)
        state = init_state(cells, spawn, chem, chain, depth_cfg, jax.random.PRNGKey(5))
        hist, _final = trace(state)
        jax.block_until_ready(hist["food"])
        assert hist["food"].shape == (15, 1)
        assert hist["material"].shape == (15, 12, 8, 12)
        parts = chain_parts(hist, np.asarray(cells.material), meta, chem)
        assert set(parts) == {"berm_dug", "water_in_terrace", "seed_placed", "plant_sprouted"}
        foods.append(np.asarray(hist["food"]))
    np.testing.assert_array_equal(foods[0], foods[1])

    adapt_cfg = WorldConfig(grid=Config(12, 8, 12), max_agents=1, physics_ticks=2)
    chem1, chem2 = phase_chems(chem)
    adaptive = AdaptiveForager()
    adapt_trace = make_trace_fn(adaptive, adapt_cfg, chem1, 15, chem2=chem2, shift_step=5)
    cells, spawn = build_adaptation_task(adapt_cfg.grid, chem, 0)
    state = init_state(cells, spawn, chem1, adaptive, adapt_cfg, jax.random.PRNGKey(5))
    hist, _final = adapt_trace(state)
    assert hist["food"].shape == (15, 1)
    assert bool(jnp.all(jnp.isfinite(hist["food"])))
