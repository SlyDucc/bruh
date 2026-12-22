"""Fast CPU tests for the seeded ecosystem generator and sweep parameters.

The generator is world content in `scenarios/environments/`, so it is tested here
on tiny and default grids. No gate script runs under pytest.
"""

import jax
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog, rate_to_chance
from evolutionary_neural_networks.matter.health import measure_health
from evolutionary_neural_networks.matter.physics.heat import heat_pass
from evolutionary_neural_networks.matter.schema.base import LIQUID
from evolutionary_neural_networks.matter.step import run_ticks
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells, material_id
from evolutionary_neural_networks.scenarios.environments.sweep_params import SweepParams, apply_sweep_params

TINY_GRID = Config(12, 10, 12)


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def _counts(material, chem) -> dict[str, int]:
    return {name: int((material == material_id(chem, name)).sum()) for name in chem.names}


def _edible_count(material, chem) -> int:
    return int(np.asarray(chem.edible)[material].sum())


def test_ecosystem_deterministic_per_seed(chem) -> None:
    first = build_ecosystem_cells(TINY_GRID, chem, 0)
    again = build_ecosystem_cells(TINY_GRID, chem, 0)
    np.testing.assert_array_equal(np.asarray(first.material), np.asarray(again.material))
    np.testing.assert_array_equal(np.asarray(first.burn), np.asarray(again.burn))


def test_ecosystem_differs_across_seeds(chem) -> None:
    seed0 = build_ecosystem_cells(TINY_GRID, chem, 0)
    seed1 = build_ecosystem_cells(TINY_GRID, chem, 1)
    assert not np.array_equal(np.asarray(seed0.material), np.asarray(seed1.material))


def test_ecosystem_required_features_on_tiny_grid(chem) -> None:
    cells = build_ecosystem_cells(TINY_GRID, chem, 0)
    material = np.asarray(cells.material)
    counts = _counts(material, chem)
    for name in ("soil", "rock", "clay", "water", "sand", "plant", "seed", "fruit", "wood", "fire", "oil"):
        assert counts[name] >= 1, name
    assert _edible_count(material, chem) >= 1
    fire_id = material_id(chem, "fire")
    assert (np.asarray(cells.burn)[material == fire_id] > 0).all()


def test_ecosystem_no_solid_above_water_at_tick_zero(chem) -> None:
    cells = build_ecosystem_cells(TINY_GRID, chem, 0)
    material = np.asarray(cells.material)
    empty = np.asarray(chem.empty, dtype=bool)
    state = np.asarray(chem.state)
    above = material[:, 1:, :]
    capped = (material[:, :-1, :] == material_id(chem, "water")) & ~empty[above] & (state[above] != LIQUID)
    assert not capped.any()


def test_ecosystem_valid_material_ids(chem) -> None:
    cells = build_ecosystem_cells(TINY_GRID, chem, 1)
    material = np.asarray(cells.material)
    assert material.min() >= 0
    assert material.max() < len(chem.names)


def test_ecosystem_tiny_grid_does_not_crash(chem) -> None:
    cells = build_ecosystem_cells(Config(8, 8, 8), chem, 3)
    material = np.asarray(cells.material)
    assert material.shape == (8, 8, 8)
    assert _counts(material, chem)["water"] >= 1


def test_ecosystem_default_grid_edible_at_least_15(chem) -> None:
    cells = build_ecosystem_cells(Config(32, 16, 32), chem, 0)
    assert _edible_count(np.asarray(cells.material), chem) >= 15


def test_ecosystem_terrain_slopes_and_level_pond(chem) -> None:
    """Ground columns have at most 1-cell 8-neighbor slope and the pond surface is flat and rim-flush."""
    ground_ids = {material_id(chem, name) for name in ("soil", "clay", "rock")}
    water_id, oil_id = material_id(chem, "water"), material_id(chem, "oil")
    for seed in range(4):
        mat = np.asarray(build_ecosystem_cells(Config(32, 16, 32), chem, seed).material)
        inner = mat[1:-1, 1:-1, 1:-1]
        is_ground = np.isin(inner, list(ground_ids))
        is_pond = (inner == water_id) | (inner == oil_id)
        pond_cols = is_pond.any(axis=1)
        assert pond_cols.any()
        pond_tops = np.where(pond_cols, inner.shape[1] - 1 - np.argmax(is_pond[:, ::-1, :], axis=1), -1)
        water_level = int(pond_tops[pond_cols][0])
        assert (pond_tops[pond_cols] == water_level).all()
        ground_top = np.where(is_ground.any(axis=1), inner.shape[1] - 1 - np.argmax(is_ground[:, ::-1, :], axis=1), -1)
        surface = np.where(pond_cols, water_level, ground_top)
        for dx, dz in ((1, 0), (0, 1), (1, 1), (1, -1)):
            sx = slice(max(0, -dx), surface.shape[0] - max(0, dx))
            sz = slice(max(0, -dz), surface.shape[1] - max(0, dz))
            nx = slice(max(0, dx), surface.shape[0] - max(0, -dx))
            nz = slice(max(0, dz), surface.shape[1] - max(0, -dz))
            assert np.abs(surface[sx, sz] - surface[nx, nz]).max() <= 1
        pond_bot = np.where(pond_cols, np.argmax(is_pond, axis=1), -1)
        padded = np.pad(pond_cols, 1, constant_values=False)
        all_pond_nb = np.logical_and.reduce(
            [
                padded[1 + dx : 1 + dx + pond_cols.shape[0], 1 + dz : 1 + dz + pond_cols.shape[1]]
                for dx in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ]
        )
        shore_rim = pond_cols & ~all_pond_nb
        assert (pond_bot[shore_rim] == water_level).all()


def test_apply_sweep_params_updates_fields_and_keeps_base(chem) -> None:
    soil_id = material_id(chem, "soil")
    mud_id = material_id(chem, "mud")
    plant_id = material_id(chem, "plant")
    wood_id = material_id(chem, "wood")
    base_heat = float(chem.heat_speedup)
    base_emit = float(np.asarray(chem.emit_chance)[plant_id, 0])
    base_age = int(np.asarray(chem.max_age)[plant_id])
    base_flammability = float(np.asarray(chem.flammability)[wood_id])
    base_burn_heat = float(np.asarray(chem.burn_heat)[plant_id])

    water_id = material_id(chem, "water")
    air_id = material_id(chem, "air")
    base_evap_chance = float(np.asarray(chem.chance)[water_id, air_id, 0])

    params = SweepParams(
        heat_speedup=800000.0,
        evap_rate=0.05,
        plant_emit_rate=0.2,
        plant_max_age=99,
        flammability_scale=1.5,
        burn_heat_scale=2.0,
    )
    swept = apply_sweep_params(chem, params)
    tick_s = float(chem.tick_s)

    assert float(swept.heat_speedup) == pytest.approx(800000.0)
    assert float(np.asarray(swept.chance)[water_id, air_id, 0]) == pytest.approx(rate_to_chance(0.05, tick_s))
    assert not np.asarray(swept.emit_chance)[[soil_id, mud_id]].any()
    assert float(np.asarray(swept.emit_chance)[plant_id, 0]) == pytest.approx(rate_to_chance(0.2, tick_s))
    assert int(np.asarray(swept.max_age)[plant_id]) == 99
    assert float(np.asarray(swept.flammability)[wood_id]) == pytest.approx(min(1.0, base_flammability * 1.5))
    assert float(np.asarray(swept.burn_heat)[plant_id]) == pytest.approx(base_burn_heat * 2.0)

    assert float(chem.heat_speedup) == pytest.approx(base_heat)
    assert float(np.asarray(chem.emit_chance)[plant_id, 0]) == pytest.approx(base_emit)
    assert int(np.asarray(chem.max_age)[plant_id]) == base_age
    assert float(np.asarray(chem.chance)[water_id, air_id, 0]) == pytest.approx(base_evap_chance)


def test_ecosystem_wood_above_fire_and_plant_near_wood(chem) -> None:
    cells = build_ecosystem_cells(TINY_GRID, chem, 0)
    material = np.asarray(cells.material)
    fire_id = material_id(chem, "fire")
    wood_id = material_id(chem, "wood")
    plant_id = material_id(chem, "plant")
    fires = np.argwhere(material == fire_id)
    assert len(fires) >= 1
    checked = 0
    for x, y, z in fires:
        if y + 1 < TINY_GRID.size_y - 1:
            assert material[x, y + 1, z] == wood_id
            checked += 1
    assert checked >= 1
    wood_cols = {(int(x), int(z)) for x, _y, z in np.argwhere(material == wood_id)}
    plant_cols = {(int(x), int(z)) for x, _y, z in np.argwhere(material == plant_id)}
    assert wood_cols and plant_cols
    assert min(max(abs(px - wx), abs(pz - wz)) for px, pz in plant_cols for wx, wz in wood_cols) <= 2


@pytest.mark.slow
def test_pond_surface_reaches_25c_under_heat_ticks(chem) -> None:
    """Geothermal warming lifts at least one pond surface water cell to 25 degrees.

    Heat-only ticks isolate the boundary warming. An offline probe
    on this grid reached a pond surface maximum of about 26.4 degrees
    within 100 ticks. Marked
    slow because the jitted heat graph on a 16 cubed grid takes
    several seconds to compile on CPU.
    """
    cells = build_ecosystem_cells(Config(16, 16, 16), chem, 0)
    material0 = np.asarray(cells.material)
    water_id = material_id(chem, "water")
    is_water = material0 == water_id
    above_water = np.zeros_like(is_water)
    above_water[:, :-1, :] = is_water[:, 1:, :]
    surface = is_water & ~above_water
    assert surface.any()
    run_100_ticks = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 100, passes=(heat_pass,)))
    out = run_100_ticks(cells, jax.random.PRNGKey(0))
    still_water = surface & (np.asarray(out.material) == water_id)
    assert still_water.any()
    temps = np.asarray(out.temp, dtype=np.float32)
    assert float(temps[still_water].max()) >= 25.0


@pytest.mark.slow
def test_ecosystem_rollout_ignites_overhang_wood(chem) -> None:
    """A short rollout on the tiny grid ignites the wood over the fire pocket.

    World seed 1 with run key 0 was probed offline: the motion-safe
    detector counts 1 ignition in 60 ticks. The jitted health graph
    takes about 26 seconds to compile on CPU, so this test is slow.
    """
    cells = build_ecosystem_cells(TINY_GRID, chem, 1)
    report = jax.jit(lambda c, k: measure_health(c, chem, k, 1, 60))(cells, jax.random.PRNGKey(0))
    assert int(report.cycles.ignitions) > 0
