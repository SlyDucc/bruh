"""Tests for the ADR 0013 Stage 2 forage-under-change builders and rollout."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.scenarios.tasks.stage2 import (
    build_stage2_cells,
    draw_shift_schedule,
    init_population_from_genome,
    make_stage2_rollout,
    stage2_chems,
)
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.tensors import tree_stack


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog()


class _EatStepBrain:
    """Stub brain alternating stationary eat and forward steps by carry count."""

    def initialize_carry(self, key, obs=None):
        return {"n": torch.zeros((), dtype=torch.int32)}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        eat = (carry["n"] % 2) == 0
        slots = torch.arange(13)
        logits = torch.where((slots == 3) | (slots >= 7), -0.9, 0.0)
        logits = torch.where(((slots == 1) & ~eat) | ((slots == 8) & eat), 0.9, logits)
        return BrainAction(logits=logits), {"n": carry["n"] + 1}


def test_stage2_chems_swap_cues_and_stop_fruit_rot(chem: Chemistry) -> None:
    """Chemistries swap cue values cleanly and fruit never rots; others untouched."""
    chem_a, chem_b = stage2_chems(chem)
    fruit = chem.names.index("fruit")
    seed = chem.names.index("seed")
    for swapped in (chem_a, chem_b):
        assert int(swapped.max_age[fruit]) == 0
    assert float(chem_a.energy[fruit]) == 60.0 and float(chem_a.energy[seed]) == 0.0
    assert float(chem_a.toxicity[fruit]) == 0.0 and float(chem_a.toxicity[seed]) == 25.0
    assert float(chem_b.energy[fruit]) == 0.0 and float(chem_b.energy[seed]) == 60.0
    assert float(chem_b.toxicity[fruit]) == 25.0 and float(chem_b.toxicity[seed]) == 0.0
    others = np.ones(len(chem.names), dtype=bool)
    others[[fruit, seed]] = False
    for field in ("energy", "toxicity"):
        np.testing.assert_array_equal(
            np.asarray(getattr(chem_a, field))[others], np.asarray(getattr(chem, field))[others]
        )
        np.testing.assert_array_equal(
            np.asarray(getattr(chem_b, field))[others], np.asarray(getattr(chem, field))[others]
        )
    np.testing.assert_array_equal(np.asarray(chem_a.max_age)[others], np.asarray(chem.max_age)[others])


def test_build_stage2_cells_balanced_deterministic_with_valid_spawns(chem: Chemistry) -> None:
    grid = Config(20, 10, 20)
    cells, spawn = build_stage2_cells(grid, chem, seed=7, n_agents=4)
    material = np.asarray(cells.material)
    assert int((material == chem.names.index("fruit")).sum()) == 32
    assert int((material == chem.names.index("seed")).sum()) == 32
    assert spawn.shape == (4, 3)
    assert np.all(spawn[:, 1] == 3)
    assert len({tuple(row) for row in spawn.tolist()}) == 4
    air = chem.names.index("air")
    assert all(int(material[tuple(pos)]) == air for pos in spawn)
    soil = chem.names.index("soil")
    assert np.all(material[1:-1, 1:3, 1:-1] == soil)
    again, again_spawn = build_stage2_cells(grid, chem, seed=7, n_agents=4)
    np.testing.assert_array_equal(np.asarray(again.material), material)
    np.testing.assert_array_equal(again_spawn, spawn)
    other, _spawn2 = build_stage2_cells(grid, chem, seed=8, n_agents=4)
    assert not np.array_equal(np.asarray(other.material), material)


def test_build_stage2_cells_smoke_grid_default_per_cue(chem: Chemistry) -> None:
    cells, _spawn = build_stage2_cells(Config(8, 8, 8), chem, seed=0, n_agents=4)
    material = np.asarray(cells.material)
    assert int((material == chem.names.index("fruit")).sum()) == 4
    assert int((material == chem.names.index("seed")).sum()) == 4


def test_draw_shift_schedule_deterministic_balanced_in_range() -> None:
    first = draw_shift_schedule(123, steps=100)
    assert first == draw_shift_schedule(123, steps=100)
    assert draw_shift_schedule(123, steps=100, polarity=1)[0] == 1
    assert 35 <= first[1] <= 65
    polarities = {draw_shift_schedule(seed, steps=100)[0] for seed in range(20)}
    assert polarities == {0, 1}


def test_rollout_flips_valence_at_each_worlds_shift(chem: Chemistry) -> None:
    """Eating fruit pays 60 before the shift and 0 after it, reversed by polarity.

    Three steps are the minimum that exercises both sides of the shift at step 2 (offsets 0-1 before, offset 2 after).
    """
    chem_a, chem_b = stage2_chems(chem)
    # Smallest even cube keeping spawn (2, 3, 3) and fruit (3..4, 3, 3)
    # in the interior, off the bedrock shell (cells.Config needs even >= 4).
    grid = Config(6, 6, 6)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=1)
    material = np.full((6, 6, 6), chem.names.index("air"), dtype=np.uint8)
    bedrock = chem.names.index("bedrock")
    material[0, :, :] = bedrock
    material[-1, :, :] = bedrock
    material[:, 0, :] = bedrock
    material[:, -1, :] = bedrock
    material[:, :, 0] = bedrock
    material[:, :, -1] = bedrock
    material[1:-1, 1:3, 1:-1] = chem.names.index("soil")
    fruit = chem.names.index("fruit")
    material[3, 3, 3] = fruit
    material[4, 3, 3] = fruit
    brain = _EatStepBrain()

    mat = torch.as_tensor(material)
    cells = initial_cells(grid, chem).replace(material=mat, temp=chem.start_temp[mat.long()].bfloat16())
    spawn = torch.tensor([[2, 3, 3]], dtype=torch.int32)
    state = init_world(cfg, chem_a, brain, rng.key(0), spawn_pos=spawn, cells=cells)
    states = tree_stack([state] * 4)
    rollout = make_stage2_rollout(chem_a, chem_b, brain, cfg, steps=3)
    pre, post, alive = rollout(states, torch.zeros((4, 1)), torch.tensor([0, 1, 0, 1]), torch.tensor([2, 2, 3, 0]))
    np.testing.assert_array_equal(pre[:, 0], [60.0, 0.0, 120.0, 0.0])
    np.testing.assert_array_equal(post[:, 0], [0.0, 60.0, 0.0, 120.0])
    np.testing.assert_array_equal(alive[:, 0], [3.0] * 4)


def test_init_population_from_genome_keeps_slot_zero_exact() -> None:
    """The first genome is exact and mutation preserves shapes and binary masks."""
    cfg = matter_brain_config(GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=4, GROW_HORMONES=0)
    brain = GrowingBrain(cfg)
    key = rng.key(3)
    genome = brain.init(key, brain.initialize_carry(key, None), BrainObs.zeros(cfg))
    pop = init_population_from_genome(genome, 3, rng.key(4), growing_mutator(cfg), 0.05)
    assert pop.keys() == genome.keys()
    for name, leaf in pop.items():
        assert leaf.shape == (3, *genome[name].shape)
        assert torch.equal(leaf[0], genome[name])
        assert torch.isfinite(leaf.float()).all()
        if "mask" in name:
            assert set(torch.unique(leaf).tolist()) <= {0.0, 1.0}
