"""Check Sim world generation through the public PyTorch adapter."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import environment, generation, native
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_leaves

GRID = Config(8, 6, 10)
HABITATS = ("groves", "valleys", "washes")


@pytest.fixture
def material(chem):
    ids = torch.full(GRID.shape, chem.names.index("bedrock"), dtype=torch.int64)
    ids[1:-1, 1:-1, 1:-1] = chem.names.index("air")
    ids[1:-1, 1, 1:-1] = chem.names.index("soil")
    return ids


def test_default_world_replays_the_seeded_ecosystem(chem):
    grid = Config(16, 10, 16)
    assert generation.default_environment() == "ecosystem"
    assert "ecosystem" in generation.environment_names()
    assert "stage3" in generation.world_presets()
    world = generation.generate_world(grid, chem, seed=17)
    replay = generation.generate_world(grid, chem, seed=17, preset="ecosystem")
    for actual, expected in zip(tree_leaves(world.cells), tree_leaves(replay.cells), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert world.spawn.shape == (0, 3)
    assert world.metadata == {}
    assert world.cells.moisture.any()
    assert not torch.equal(world.cells.material, generation.generate_world(grid, chem, seed=18).cells.material)


@pytest.mark.parametrize("preset", HABITATS)
def test_habitats_preserve_full_seeds_and_optional_food_scatter(chem, preset):
    grid = Config(32, 16, 32)
    seed = 2**63 + 17
    assert preset in generation.environment_names()
    assert preset in generation.world_presets()
    world = generation.generate_world(grid, chem, seed, preset=preset)
    assert world.spawn.shape == (0, 3) and world.metadata == {}
    replay = generation.generate_world(grid, chem, seed, preset=preset)
    for actual, expected in zip(tree_leaves(world.cells), tree_leaves(replay.cells), strict=True):
        assert torch.equal(actual, expected)
    low_bits = generation.generate_world(grid, chem, 17, preset=preset)
    assert not torch.equal(world.cells.material, low_bits.cells.material)

    extra = generation.generate_world(grid, chem, seed, preset=preset, extra_food_density=0.05)
    scattered = generation.scatter_food(world.cells.material, chem, seed, density=0.05, foods=())
    np.testing.assert_array_equal(extra.cells.material.numpy(), scattered)
    assert not torch.equal(extra.cells.material, world.cells.material)


@pytest.mark.parametrize("preset", (None, *HABITATS))
def test_terrain_supplies_safe_positions_for_observations(chem, preset):
    config = WorldConfig(Config(16, 10, 16), max_agents=3)
    world = generation.generate_world(config.grid, chem, preset=preset)
    sites = generation.safe_spawn_spots(world.cells, chem)
    spawn = generation.choose_spawns(sites, config.max_agents)
    frame = environment.reset(config, chem, randomness.key(0), spawn_pos=spawn, cells=world.cells)
    assert frame.bodies.alive.all()
    np.testing.assert_array_equal(frame.bodies.pos.numpy(), spawn)
    readings = environment.observe(frame, chem, config.body)
    assert readings.spatial.shape == (3, 54, 10)
    assert readings.scalar.shape == (3, 16)


@pytest.mark.parametrize("preset", ("ecosystem", *HABITATS))
def test_sample_spawns_replays_distinct_safe_positions_in_body_order(chem, preset):
    config = WorldConfig(Config(32, 16, 32), max_agents=2)
    world = generation.generate_world(config.grid, chem, 17, preset=preset)
    spots = generation.safe_spawn_spots(world.cells, chem)
    seed = 2**63 + 17
    spawn = generation.sample_spawns(spots, 2, seed)
    assert spawn.shape == (2, 3) and spawn.dtype == np.int32
    assert len(set(map(tuple, spawn))) == 2
    assert set(map(tuple, spawn)) <= set(map(tuple, spots))
    repeated = np.concatenate((spots, spots[::2])).astype(np.int64)[::-1]
    before = repeated.copy()
    np.testing.assert_array_equal(generation.sample_spawns(repeated, 2, seed=seed), spawn)
    np.testing.assert_array_equal(repeated, before)
    low_bits = generation.sample_spawns(spots, 2, 17)
    for slot in range(config.max_agents):
        assert not np.array_equal(low_bits[slot], spawn[slot])

    frame = environment.reset(config, chem, randomness.key(17), spawn_pos=spawn, cells=world.cells)
    np.testing.assert_array_equal(frame.bodies.pos.numpy(), spawn)
    assert frame.bodies.alive.all()


def test_sample_spawns_keeps_body_columns_when_vegetation_changes_the_surface_height(chem):
    grid = Config(32, 16, 32)
    starts = []
    for preset in ("valleys", "washes"):
        cells = generation.generate_world(grid, chem, 17, preset=preset).cells
        spots = generation.safe_spawn_spots(cells, chem)
        starts.append(generation.sample_spawns(spots, len(spots), 17))
    valleys, washes = starts
    np.testing.assert_array_equal(valleys[:, (0, 2)], washes[:, (0, 2)])
    assert np.any(valleys[:, 1] != washes[:, 1])


def test_sample_spawns_validates_positions_unique_count_and_seed():
    repeated = np.array([[1, 2, 3], [1, 2, 3]], dtype=np.int32)
    for invalid in (repeated[:, :2], repeated.astype(float), repeated.astype(np.int64) + 2**31):
        with pytest.raises(ValueError, match="spawn"):
            generation.sample_spawns(invalid, 1, 0)
    for count in (0, 2):
        with pytest.raises(ValueError):
            generation.sample_spawns(repeated, count, 0)
    for seed in (-1, 2**64):
        with pytest.raises(ValueError, match="seed"):
            generation.sample_spawns(repeated, 1, seed)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def test_terrain_batch_uses_the_current_catalog_and_policy_device(device):
    config = WorldConfig(Config(16, 10, 16), max_agents=3)
    chem = compile_catalog(device=device)
    evaluator = ForagingEvaluator(chem, config, steps=1)
    first, spawn = evaluator._terrain((7, 42))
    chem.start_temp[chem.names.index("air")] = -12
    second, replay = evaluator._terrain((7, 42))
    assert all(field.device == chem.state.device for field in tree_leaves(second))
    assert torch.equal(first.material, second.material)
    assert not torch.equal(first.temp, second.temp)
    torch.testing.assert_close(second.temp, chem.start_temp[second.material.long()].bfloat16())
    np.testing.assert_array_equal(spawn, replay)


def test_room_layout_matches_the_generated_cells(chem):
    world = generation.generate_world(Config(16, 8, 16), chem, preset="stage3", side=2)
    assert world.spawn.shape == (1, 3)
    assert world.spawn.dtype == np.int32
    assert world.cells.material[tuple(world.spawn[0])] == chem.names.index("air")
    assert world.metadata["side"] == 2
    mask = world.metadata["berm_mask"]
    assert mask.shape == (16, 16) and mask.dtype == np.bool_
    assert mask.any()
    np.testing.assert_array_equal(mask, world.cells.material[:, 3, :].numpy() == chem.names.index("clay"))
    x, y, z = world.metadata["berm"].T
    assert mask.sum() == len(x)
    assert (world.cells.material[x, y, z] == chem.names.index("clay")).all()


def test_each_generation_reads_edits_to_strided_catalog_tables(chem):
    temperatures = torch.stack((chem.start_temp, chem.start_temp), dim=1)[:, 1]
    catalog = chem.replace(start_temp=temperatures)
    original = generation.generate_world(GRID, catalog, preset="blank")
    temperatures[chem.names.index("air")] = -12
    edited = generation.generate_world(GRID, catalog, preset="blank")
    assert original.cells.temp[1, 1, 1] != edited.cells.temp[1, 1, 1]
    assert edited.cells.temp[1, 1, 1] == -12


@pytest.mark.parametrize("device", ["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def test_strided_material_uses_catalog_temperatures_and_device(material, device):
    chem = compile_catalog(device=device)
    ice = chem.names.index("ice")
    chem.start_temp[ice] = -42
    material[2, 3, 5] = ice
    ids = material.to(device).transpose(0, 2).contiguous().transpose(0, 2)
    cells = generation.generate_world(GRID, chem, material=ids).cells
    assert all(field.device == chem.state.device for field in tree_leaves(cells))
    torch.testing.assert_close(cells.material, ids.byte())
    torch.testing.assert_close(cells.temp, chem.start_temp[ids].bfloat16())
    assert not cells.moisture.any()


@pytest.mark.parametrize("bad_id", [-256, 256])
def test_invalid_ids_cannot_wrap_to_a_valid_byte(chem, material, bad_id):
    material[1, 1, 1] = bad_id
    with pytest.raises(ValueError):
        generation.generate_world(GRID, chem, preset="blank", material=material)


def test_custom_material_requires_the_grid_shape_integer_ids_and_shell(chem, material):
    with pytest.raises(ValueError, match="preset layout"):
        generation.generate_world(GRID, chem, preset="stage3", material=material)
    with pytest.raises(ValueError):
        generation.generate_world(GRID, chem, preset="blank", material=material.transpose(0, 2))
    with pytest.raises(ValueError):
        generation.generate_world(GRID, chem, preset="blank", material=material.float())
    material[0, 2, 3] = chem.names.index("air")
    with pytest.raises(ValueError):
        generation.generate_world(GRID, chem, preset="blank", material=material)


def test_food_and_spawns_avoid_water_without_editing_the_input(chem, material):
    material[1, 2, 1] = chem.names.index("water")
    cells = generation.generate_world(GRID, chem, preset="blank", material=material).cells
    spots = generation.safe_spawn_spots(cells, chem)
    np.testing.assert_array_equal(generation.choose_spawns(spots, 2), [[1, 2, 2], [6, 2, 8]])
    before = cells.material.clone()
    scattered = generation.scatter_food(cells.material, chem, seed=4, density=1, foods=("fruit",))
    expected = material.byte()
    expected[1:-1, 2, 1:-1] = chem.names.index("fruit")
    expected[1, 2, 1] = chem.names.index("water")
    np.testing.assert_array_equal(scattered, expected.numpy())
    assert torch.equal(cells.material, before)
