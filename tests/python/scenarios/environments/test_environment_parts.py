"""Check the spawn, canvas, and sweep helpers that the environment builders share."""

from dataclasses import asdict

import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.environments import biomes, build_environment_cells, ecosystem
from evolutionary_neural_networks.scenarios.environments.canvas import Canvas
from evolutionary_neural_networks.scenarios.environments.spawn import cluster_spawns, spread_spawns
from evolutionary_neural_networks.scenarios.environments.sweep_params import SweepParams, apply_sweep_params

GRID = Config(8, 10, 8)


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


@pytest.fixture
def canvas(chem):
    """Return a canvas with four soil cells in each column."""
    canvas = Canvas.blank(GRID, chem)
    canvas.lay_ground(np.full((8, 8), 4))
    return canvas


def _column(canvas, x, z):
    return [canvas.chem.names[i] for i in canvas.material[x, 1:8, z]]


def test_a_solo_agent_starts_in_the_middle():
    spots = np.arange(15).reshape(5, 3)
    np.testing.assert_array_equal(spread_spawns(spots, 1), spots[2:3])


def test_cluster_distance_covers_both_floor_axes():
    spots = np.array([[x, 3, z] for x in range(9) for z in range(9)])
    for seed in range(4):
        assert np.ptp(cluster_spawns(spots, 9, seed)[:, [0, 2]], axis=0).max() <= 4


def test_flood_fills_to_the_ground_level_and_blocks_later_features(canvas):
    canvas.flood([(2, 3)], depth=2, floor="clay")
    assert _column(canvas, 2, 3) == ["soil", "clay", "water", "water", "air", "air", "air"]
    assert canvas.wet[2, 3] and (2, 3) not in canvas.dry_columns()


def test_basin_is_level_and_at_least_one_cell_deep(canvas):
    canvas.top[2, 2], canvas.material[2, 3:5, 2] = 2, 0
    canvas.fill_basin(4)
    assert _column(canvas, 2, 2) == ["soil", "soil", "water", "water", "air", "air", "air"]
    assert _column(canvas, 5, 5) == ["soil", "soil", "soil", "water", "air", "air", "air"]
    assert not canvas.dry_columns()


def test_scatter_stacks_the_given_height(canvas):
    canvas.scatter(np.random.default_rng(0), [(3, 3)], "rock", 1, height=2)
    assert _column(canvas, 3, 3)[4:] == ["rock", "rock", "air"]


def test_near_uses_chebyshev_distance(canvas):
    targets = np.zeros((8, 8), bool)
    targets[4, 4] = True
    near = canvas.near(canvas.columns(), targets, 1)
    assert sorted(near) == [(x, z) for x in (3, 4, 5) for z in (3, 4, 5)]


def test_pond_distances_reach_the_nearest_column_without_wrapping():
    pond = np.zeros((8, 128), bool)
    pond[2, 1:4] = True
    pond[6, 12] = True
    x, z = np.indices(pond.shape)
    for targets in (pond, ~pond):
        direct = np.minimum.reduce([np.maximum(abs(x - i), abs(z - j)) for i, j in np.argwhere(targets)])
        np.testing.assert_array_equal(ecosystem._column_distances(targets), direct)


def test_equal_scatter_places_the_remainder(canvas):
    biomes._scatter_equal(canvas, np.random.default_rng(0), ("sand", "rock", "wood"), 8)
    counts = [int((canvas.material == canvas.id(name)).sum()) for name in ("sand", "rock", "wood")]
    assert counts == [3, 3, 2]


def test_biomes_start_with_their_own_soil_moisture(chem):
    grid = Config(16, 10, 16)
    soil = chem.names.index("soil")
    wetness = {}
    for name in ("wetland", "arid", "forest", "highlands"):
        cells = build_environment_cells(name, grid, chem, 0)
        wetness[name] = np.median(np.asarray(cells.moisture, np.float32)[np.asarray(cells.material) == soil])
    assert wetness["wetland"] > wetness["highlands"] > wetness["forest"] > wetness["arid"]


def test_highlands_food_grows_on_the_high_ground(chem, monkeypatch):
    seen = []
    scatter = Canvas.scatter

    def record(canvas, rng, cols, name, count, height=1):
        heights = canvas.top[1:-1, 1:-1]
        seen.append((name, [canvas.top[c] for c in cols], float(np.quantile(heights, 0.6))))
        scatter(canvas, rng, cols, name, count, height)

    monkeypatch.setattr(Canvas, "scatter", record)
    build_environment_cells("highlands", Config(32, 16, 32), chem, 0)
    for name, heights, high in seen[:2]:
        assert name in ("plant", "fruit") and min(heights) >= int(high)


def test_a_low_flat_highland_is_not_flooded(chem, monkeypatch):
    """A lake over most of the ground would leave no room for food or agents."""
    monkeypatch.setattr(biomes, "smooth_heights", lambda rng, grid, lo, hi, coarse: np.full((16, 16), 3))
    cells = build_environment_cells("highlands", Config(16, 10, 16), chem, 0)
    assert not (np.asarray(cells.material) == chem.names.index("water")).any()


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
