"""Tests for the Stage 4 building rollout wiring (ADR 0013, brief 176)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.scripted import DamBuilder
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.building import build_building_cells, make_building_rollout
from evolutionary_neural_networks.scenarios.genome_io import load_genome, tile_genome

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
STAGE3_GENOME = Path(__file__).resolve().parents[2] / "experiments/results/stage3-run1/best_genome.npz"
GRID = Config(14, 8, 14)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _one_world(chem, cfg, brain, seed=0, side=0):
    """Build one dam world and its starting state for `brain`."""
    cells, spawn, meta = build_building_cells(cfg.grid, chem, seed=seed, side=side)
    state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)
    states = jax.tree.map(lambda x: x[None, ...], state)
    masks = (jnp.asarray(meta["breach_mask"])[None, ...], jnp.asarray(meta["garden_soil_mask"])[None, ...])
    return states, masks


def test_allow_place_false_blocks_dam(chem: Chemistry) -> None:
    """DamBuilder never places or dams when the body config denies placing."""
    cfg = WorldConfig(grid=GRID, body=BodyConfig(inventory_size=4, allow_place=False), max_agents=1, physics_ticks=4)
    agent = DamBuilder()
    states, masks = _one_world(chem, cfg, agent)
    genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, 1) + x.shape), agent.default_params())
    rollout = make_building_rollout(chem, agent, cfg, steps=40)
    _food, _alive, placed, dam, _retained, verified = rollout(states, genomes, *masks)
    assert not bool(np.asarray(placed).any())
    assert not bool(np.asarray(dam).any())
    assert not bool(np.asarray(verified).any())


def test_stage3_genome_runs_building_rollout(chem: Chemistry) -> None:
    """The Stage 3 genome (inventory 1) loads and runs at inventory 4."""
    if not STAGE3_GENOME.is_file():
        pytest.skip("stage3-run1 genome not present in this checkout")
    genome, loaded_cfg, _meta = load_genome(STAGE3_GENOME)
    brain_cfg = {**matter_brain_config(), **(loaded_cfg or {})}
    brain = GrowingBrain(brain_cfg)
    cfg = WorldConfig(grid=GRID, body=BodyConfig(inventory_size=4, allow_place=True), max_agents=1, physics_ticks=4)
    states, masks = _one_world(chem, cfg, brain, seed=7, side=1)
    tiled = tile_genome(genome, 1)
    genomes = jax.tree.map(lambda x: x.reshape((1, 1) + x.shape[1:]), tiled)
    rollout = make_building_rollout(chem, brain, cfg, steps=2)
    food, alive, _placed, dam, _retained, _verified = rollout(states, genomes, *masks)
    assert np.asarray(food).shape == (1, 1)
    assert np.isfinite(np.asarray(food)).all()
    assert np.asarray(alive).shape == (1, 1)
    assert np.asarray(dam).shape == (1,)
