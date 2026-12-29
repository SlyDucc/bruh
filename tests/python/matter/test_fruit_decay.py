"""Check the fate of fruit on the ground and on the last possible bite."""

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.health import CycleCounts, build_health_masks, detect_tick_cycles
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import environment, native
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks, run_ticks


@pytest.fixture(params=["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def catalog(request):
    with torch.device(request.param):
        yield compile_catalog()


def test_uneaten_fruit_leaves_one_fresh_seed_at_its_age_limit(catalog):
    chem = catalog
    fruit, seed, plant, rot = (chem.names.index(k) for k in ("fruit", "seed", "plant", "rot"))
    assert chem.max_age[fruit] == 80
    assert torch.all(chem.emit_product[fruit] < 0)
    assert not chem.emit_chance[fruit].any()
    cells = initial_cells(Config(10, 10, 10), chem)
    site = (5, 1, 5)
    cells.material[site] = fruit
    cells.material[2, 1, 2] = plant
    cells.age[2, 1, 2] = int(chem.max_age[plant]) - 80
    key = rng.key(42)
    # Dry bedrock keeps the new seed from germinating during the same life pass.
    before = run_ticks(cells, chem, key, 0, 79, passes=("life",))
    assert before.material[site] == fruit and before.age[site] == 79
    assert not (before.material == seed).any()
    after = run_ticks(before, chem, key, 79, 1, passes=("life",))
    assert after.material[site] == seed and after.age[site] == 0
    assert (after.material == seed).sum() == 1
    assert after.material[2, 1, 2] == rot


def test_decay_and_germination_in_one_life_pass_count_both_events(catalog):
    chem = catalog
    fruit, seed, soil, plant = (chem.names.index(k) for k in ("fruit", "seed", "soil", "plant"))
    chem.emit_chance[seed, 0] = 1.0
    cells = initial_cells(Config(8, 8, 8), chem)
    site, below = (3, 2, 3), (3, 1, 3)
    cells.material[site] = fruit
    cells.age[site] = int(chem.max_age[fruit]) - 1
    cells.material[below] = soil
    cells.moisture[below] = 255
    cells.light[site] = 1
    cells.temp[site] = 20
    after = run_ticks(cells, chem, rng.key(7), 0, 1, passes=("life",))
    assert after.material[site] == plant
    assert after.moisture[below] < cells.moisture[below]
    counts, _ = detect_tick_cycles(cells, after, chem, build_health_masks(chem), CycleCounts(), torch.tensor(False))
    assert counts.maturations == counts.seed_emits == counts.sprouts == 1


def test_eating_fruit_on_the_decay_step_prevents_the_seed(catalog):
    chem = catalog
    cfg = WorldConfig(Config(8, 8, 8), max_agents=1, physics_ticks=1)
    spawn = torch.tensor([[[2, 1, 3]], [[2, 1, 3]]], dtype=torch.int32)
    state = environment.reset(cfg, chem, rng.key(7).expand(2, 2), spawn)
    state.bodies.facing.zero_()
    fruit = chem.names.index("fruit")
    state.cells.material[:, 3, 1, 3] = fruit
    state.cells.age[:, 3, 1, 3] = int(chem.max_age[fruit]) - 1
    eat = torch.tensor([[0], [1]], dtype=torch.uint8)
    commands = environment.Actions(torch.zeros(2, 1, 6), eat, torch.zeros(2, 1, 1))
    after, food, _, _ = environment.step_with_metrics(state, commands, chem, cfg)
    seed = chem.names.index("seed")
    assert food[:, 0].tolist() == [0.0, float(chem.energy[fruit])]
    assert after.cells.material[:, 3, 1, 3].tolist() == [seed, chem.names.index("air")]
    assert (after.cells.material == seed).flatten(1).sum(1).tolist() == [1, 0]


def test_seed_cycle_persists_without_agents_or_soil_growth(catalog):
    chem = catalog
    grid = Config(16, 10, 16)
    cells = build_ecosystem_cells(grid, chem, 31000)
    key = rng.key(31000)
    seed, plant, fruit, rot, soil = (chem.names.index(k) for k in ("seed", "plant", "fruit", "rot", "soil"))
    soil_count = (cells.material == soil).sum()
    for tick in range(0, 4000, 400):
        cells = run_ticks(cells, chem, key, tick, 400, rates=pass_rates_for_ticks(1))
        material = cells.material
        living = (material == seed) | (material == plant) | (material == fruit)
        assert 0 < living.sum() < grid.size_x * grid.size_z
        assert (material == rot).sum() < living.sum()
        assert (material == soil).sum() == soil_count
