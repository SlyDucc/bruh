"""Tests for the Stage 4 building rollout wiring (ADR 0013)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_genome, tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.tasks.building import build_building_cells, make_building_rollout
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.tensors import tree_map

STAGE3_GENOME = Path(__file__).resolve().parents[4] / "tests/fixtures/runs/stage3-run1/best_genome.npz"
GRID = Config(14, 8, 14)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog()


def _one_world(chem, cfg, brain, seed=0, side=0):
    cells, spawn, meta = build_building_cells(cfg.grid, chem, seed=seed, side=side)
    state = init_world(cfg, chem, brain, rng.key(0), spawn_pos=spawn, cells=cells)
    states = tree_map(lambda x: x[None, ...], state)
    masks = (torch.as_tensor(meta["breach_mask"])[None, ...], torch.as_tensor(meta["pit_mask"])[None, ...])
    return states, masks


@pytest.mark.slow
def test_stage3_genome_runs_building_rollout(chem: Chemistry) -> None:
    """The Stage 3 genome (inventory 1) loads and runs at inventory 4."""
    if not STAGE3_GENOME.is_file():
        pytest.skip("stage3-run1 genome not present in this checkout")
    genome, loaded_cfg, _meta = load_genome(STAGE3_GENOME, defaults=matter_brain_config())
    brain_cfg = loaded_cfg
    brain = GrowingBrain(brain_cfg)
    cfg = WorldConfig(grid=GRID, body=BodyConfig(inventory_size=4, allow_place=True), max_agents=1, physics_ticks=4)
    states, masks = _one_world(chem, cfg, brain, seed=7, side=1)
    tiled = tile_genome(genome, 1)
    genomes = tree_map(lambda x: x.reshape((1, 1) + x.shape[1:]), tiled)
    rollout = make_building_rollout(chem, brain, cfg, steps=2)
    food, alive, _placed, dam, _retained, _verified = rollout(states, genomes, *masks)
    assert np.asarray(food).shape == (1, 1)
    assert np.isfinite(np.asarray(food)).all()
    assert np.asarray(alive).shape == (1, 1)
    assert np.asarray(dam).shape == (1,)
