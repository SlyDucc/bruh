"""Check the spawn layouts, terrain and sweep parameters for seeded environments."""

from dataclasses import asdict

import numpy as np

from evolutionary_neural_networks.scenarios.environments import build_environment_cells
from evolutionary_neural_networks.scenarios.environments.spawn import cluster_spawns, spread_spawns
from evolutionary_neural_networks.scenarios.environments.sweep_params import SweepParams, apply_sweep_params
from evolutionary_neural_networks.sim_adapter.cells import Config


def test_a_solo_agent_starts_in_the_middle():
    spots = np.arange(15).reshape(5, 3)
    np.testing.assert_array_equal(spread_spawns(spots, 1), spots[2:3])


def test_cluster_distance_covers_both_floor_axes():
    spots = np.array([[x, 3, z] for x in range(9) for z in range(9)])
    for seed in range(4):
        assert np.ptp(cluster_spawns(spots, 9, seed)[:, [0, 2]], axis=0).max() <= 4


def test_arid_oasis_has_a_clay_floor_and_no_cover(chem):
    cells = build_environment_cells("arid", Config(32, 16, 32), chem, 0)
    material = np.asarray(cells.material)
    water = material == chem.names.index("water")
    assert water.any()
    for x, z in np.argwhere(water.any(axis=1)):
        bottom, top = np.flatnonzero(water[x, :, z])[[0, -1]]
        assert top == bottom + 1
        if bottom > 1:
            assert material[x, bottom - 1, z] == chem.names.index("clay")
        assert (material[x, top + 1 : -1, z] == chem.names.index("air")).all()


def test_arid_outcrops_are_two_cells_high(chem):
    cells = build_environment_cells("arid", Config(16, 10, 16), chem, 0)
    rocks = np.asarray(cells.material) == chem.names.index("rock")
    assert rocks.any()
    assert (rocks[:, 1:] & rocks[:, :-1]).sum() * 2 == rocks.sum()


def test_wetland_plants_grow_within_two_columns_of_water(chem):
    cells = build_environment_cells("wetland", Config(16, 10, 32), chem, 0)
    material = np.asarray(cells.material)
    plants = np.argwhere((material == chem.names.index("plant")).any(axis=1))
    pond = np.argwhere((material == chem.names.index("water")).any(axis=1))
    assert len(plants) and len(pond)
    for plant in plants:
        assert 1 <= np.abs(pond - plant).max(axis=1).min() <= 2


def test_flat_forage_splits_eight_food_cells_across_three_materials(chem):
    cells = build_environment_cells("flat_forage", Config(16, 10, 16), chem, 0)
    material = np.asarray(cells.material)
    counts = [int((material == chem.names.index(name)).sum()) for name in ("plant", "fruit", "seed")]
    assert counts == [3, 3, 2]


def test_biomes_start_with_their_own_soil_moisture(chem):
    grid = Config(16, 10, 16)
    soil = chem.names.index("soil")
    wetness = {}
    for name in ("wetland", "arid", "forest", "highlands"):
        cells = build_environment_cells(name, grid, chem, 0)
        wetness[name] = np.median(np.asarray(cells.moisture, np.float32)[np.asarray(cells.material) == soil])
    assert wetness["wetland"] > wetness["highlands"] > wetness["forest"] > wetness["arid"]


def test_highlands_food_grows_on_the_high_ground(chem):
    cells = build_environment_cells("highlands", Config(32, 16, 32), chem, 0)
    material = np.asarray(cells.material)[1:-1, :, 1:-1]
    ground = np.isin(material, [chem.names.index("soil"), chem.names.index("rock")])
    heights = ground.sum(axis=1)
    high = int(np.quantile(heights, 0.6))
    for name in ("plant", "fruit"):
        columns = (material == chem.names.index(name)).any(axis=1)
        assert columns.any() and heights[columns].min() >= high


def test_a_low_flat_highland_is_not_flooded(chem):
    """A lake over most of the ground would leave no room for food or agents."""
    cells = build_environment_cells("highlands", Config(8, 6, 8), chem, 0)
    material = np.asarray(cells.material)
    assert (material[1:-1, 2, 1:-1] == chem.names.index("soil")).all()
    assert not (material == chem.names.index("water")).any()


def test_sweep_scales_plant_and_wood_fire(chem):
    base = {"heat_speedup": 1.0, "evap_rate": 0.1, "plant_emit_rate": 0.1, "plant_max_age": 9}
    swept = apply_sweep_params(chem, SweepParams(**base, flammability_scale=0.5, burn_heat_scale=3.0))
    burning = [chem.names.index(name) for name in ("plant", "wood")]
    for name, scale in (("flammability", 0.5), ("burn_heat", 3.0)):
        old, new = np.asarray(getattr(chem, name)), np.asarray(getattr(swept, name))
        assert old[burning].all()
        expected = old.copy()
        expected[burning] *= scale
        np.testing.assert_allclose(new, expected, rtol=1e-6)
    params = SweepParams(**base, flammability_scale=0.5, burn_heat_scale=3.0)
    again = apply_sweep_params(chem, asdict(params))
    np.testing.assert_array_equal(again.burn_heat, swept.burn_heat)
