"""Check the ADR 0024 environment types: determinism, shell, food, spawn room, and the per-seed mix."""

from __future__ import annotations

import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.environments import (
    ENVIRONMENTS,
    EnvironmentMix,
    build_environment_cells,
    build_patchwork_cells,
    environment_for_seed,
    parse_mix,
    patchwork_plan,
    region_bounds,
)
from evolutionary_neural_networks.scenarios.environments.biomes import BIOMES
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.evaluation.foraging import spawn_pos

GRIDS = (Config(8, 8, 8), Config(12, 10, 12), Config(32, 16, 32))
FOOD = ("plant", "seed", "fruit")


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def _shell_is_bedrock(material: np.ndarray, bedrock: int) -> bool:
    faces = (material[0], material[-1], material[:, 0], material[:, -1], material[:, :, 0], material[:, :, -1])
    return all(bool((face == bedrock).all()) for face in faces)


@pytest.mark.parametrize("name", sorted(ENVIRONMENTS))
@pytest.mark.parametrize("grid", GRIDS, ids=lambda g: f"{g.size_x}x{g.size_y}x{g.size_z}")
def test_environment_builds_a_usable_world(chem, name, grid) -> None:
    for seed in range(3):
        cells = build_environment_cells(name, grid, chem, seed)
        material = np.asarray(cells.material)
        assert material.shape == (grid.size_x, grid.size_y, grid.size_z)
        assert _shell_is_bedrock(material, chem.names.index("bedrock")), f"{name} seed {seed}: shell"
        assert np.isin(material, [chem.names.index(n) for n in FOOD]).any(), f"{name} seed {seed}: no food"
        assert len(spawn_pos(cells, chem, 4)) == 4
        again = np.asarray(build_environment_cells(name, grid, chem, seed).material)
        np.testing.assert_array_equal(material, again, err_msg=f"{name} seed {seed}: not deterministic")


@pytest.mark.parametrize("name", sorted(ENVIRONMENTS))
def test_environment_seeds_differ(chem, name) -> None:
    grid = Config(32, 16, 32)
    first = np.asarray(build_environment_cells(name, grid, chem, 0).material)
    second = np.asarray(build_environment_cells(name, grid, chem, 1).material)
    assert (first != second).any()


def test_ecosystem_environment_is_the_ecosystem_builder(chem) -> None:
    """The default type keeps existing Stage 1 worlds bit-exact."""
    grid = Config(12, 10, 12)
    for seed in range(2):
        ours = build_environment_cells("ecosystem", grid, chem, seed)
        theirs = build_ecosystem_cells(grid, chem, seed)
        np.testing.assert_array_equal(np.asarray(ours.material), np.asarray(theirs.material))
        np.testing.assert_array_equal(np.asarray(ours.burn), np.asarray(theirs.burn))


@pytest.mark.parametrize(("size", "count"), [(8, 1), (16, 1), (32, 2), (48, 3), (64, 4)])
def test_region_bounds_tile_the_interior_with_even_spans(size, count) -> None:
    spans = region_bounds(size)
    assert len(spans) == count
    assert spans[0][0] == 1 and spans[-1][1] == size - 1
    assert all(a[1] == b[0] for a, b in zip(spans[:-1], spans[1:], strict=True))
    assert all((hi - lo) % 2 == 0 and hi > lo for lo, hi in spans)


def test_patchwork_plan_is_seeded_and_checks_biomes() -> None:
    grid = Config(64, 16, 64)
    plan = patchwork_plan(grid, 3)
    assert len(plan) == 16
    assert plan == patchwork_plan(grid, 3)
    assert len({region.biome for region in plan}) > 1
    assert len({region.seed for region in plan}) == 16
    assert {region.biome for region in patchwork_plan(grid, 3, ("arid",))} == {"arid"}
    with pytest.raises(ValueError, match="unknown"):
        patchwork_plan(grid, 3, ("swamp",))


def test_mix_parsing_and_per_seed_choice() -> None:
    mix = parse_mix("wetland, arid,arid")
    assert mix == ("wetland", "arid", "arid")
    assert [environment_for_seed(mix, s) for s in range(4)] == ["wetland", "arid", "arid", "wetland"]
    for bad in ("", "swamp", "wetland,swamp"):
        with pytest.raises(ValueError):
            parse_mix(bad)
    with pytest.raises(ValueError):
        build_environment_cells("swamp", Config(8, 8, 8), None, 0)


def test_highlands_lake_is_level_and_contained(chem) -> None:
    water = chem.names.index("water")
    air = chem.names.index("air")
    found = 0
    for seed in range(4):
        material = np.asarray(build_environment_cells("highlands", Config(32, 16, 32), chem, seed).material)
        wet = material == water
        if not wet.any():
            continue
        found += 1
        assert wet.sum() >= 20, f"seed {seed}: lake has only {wet.sum()} cells"
        tops = {int(np.nonzero(col)[0].max()) for col in wet.reshape(32, 16, 32).transpose(0, 2, 1)[wet.any(axis=1)]}
        assert len(tops) == 1, f"seed {seed}: lake surface heights {tops}"
        level = tops.pop()
        beside = np.zeros_like(wet[:, level, :])
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            beside |= np.roll(wet[:, level, :], shift, axis)
        assert not (beside & (material[:, level, :] == air)).any(), f"seed {seed}: the lake can spill"
    assert found >= 3


def test_patchwork_region_side_and_biomes(chem) -> None:
    grid = Config(32, 16, 32)
    assert len(patchwork_plan(grid, 0, side=8)) == 16
    assert len(patchwork_plan(grid, 0, side=32)) == 1
    with pytest.raises(ValueError, match="region side"):
        patchwork_plan(grid, 0, side=4)
    sand = chem.names.index("sand")
    arid_only = np.asarray(build_patchwork_cells(grid, chem, 0, ("arid",), 8).material)
    assert (arid_only[1:-1, :, 1:-1] == sand).any(axis=1).mean() > 0.5
    mix = EnvironmentMix.from_options("patchwork,arid", 8, "arid")
    np.testing.assert_array_equal(np.asarray(mix.build(grid, chem, 0).material), arid_only)
    for bad in (("swamp", 16, ""), ("arid", 4, ""), ("arid", 16, "swamp")):
        with pytest.raises(ValueError):
            EnvironmentMix.from_options(*bad)


def test_patchwork_keeps_the_cell_state_of_each_region(chem) -> None:
    """Regions keep soil moisture, plant ages, and burn, because a seed sprouts only on moist soil."""
    grid = Config(32, 16, 32)
    cells = build_patchwork_cells(grid, chem, 3)
    for region in patchwork_plan(grid, 3):
        (x0, x1), (z0, z1) = region.span_x, region.span_z
        alone = BIOMES[region.biome](Config(x1 - x0 + 2, 16, z1 - z0 + 2), chem, region.seed)
        for name in ("material", "burn", "moisture", "age"):
            got = np.asarray(getattr(cells, name))[x0:x1, :, z0:z1]
            np.testing.assert_array_equal(got, np.asarray(getattr(alone, name))[1:-1, :, 1:-1], err_msg=name)
    assert np.asarray(cells.moisture).any()
    assert np.unique(np.asarray(cells.age)).size > 1


def test_cluster_spawns_start_together_and_spread_is_unchanged(chem) -> None:
    grid = Config(32, 16, 32)
    cells = build_environment_cells("ecosystem", grid, chem, 0)
    spread = spawn_pos(cells, chem, 4)
    np.testing.assert_array_equal(spread, spawn_pos(cells, chem, 4, "spread", 9))
    cluster = spawn_pos(cells, chem, 4, "cluster", 0)
    assert len({tuple(c) for c in cluster.tolist()}) == 4
    assert np.ptp(cluster[:, [0, 2]], axis=0).max() <= 3 < np.ptp(spread[:, [0, 2]], axis=0).max()
    np.testing.assert_array_equal(cluster, spawn_pos(cells, chem, 4, "cluster", 0))
    anchors = {tuple(spawn_pos(cells, chem, 4, "cluster", s)[0]) for s in range(6)}
    assert len(anchors) > 1
    with pytest.raises(ValueError, match="spawn layout"):
        spawn_pos(cells, chem, 4, "clustr")


def test_flat_curriculum_environments_keep_level_floor_and_distractor_ratio(chem) -> None:
    grid = Config(32, 16, 32)
    soil = chem.names.index("soil")
    air = chem.names.index("air")
    foods = [chem.names.index(n) for n in FOOD]
    distractors = [chem.names.index(n) for n in ("sand", "rock", "wood")]

    flat = np.asarray(build_environment_cells("flat_forage", grid, chem, 0).material)
    assert (flat[1:-1, 1:3, 1:-1] == soil).all()
    assert (flat[1:-1, 4:-1, 1:-1] == air).all()
    assert not np.isin(flat[1:-1, 3, 1:-1], distractors).any()
    assert np.isin(flat[1:-1, 3, 1:-1], foods).sum() == 36

    dist = np.asarray(build_environment_cells("flat_distractors", grid, chem, 0).material)
    assert (dist[1:-1, 1:3, 1:-1] == soil).all()
    assert (dist[1:-1, 4:-1, 1:-1] == air).all()
    assert np.isin(dist[1:-1, 3, 1:-1], foods).sum() == 36
    assert np.isin(dist[1:-1, 3, 1:-1], distractors).sum() == 108
    # Patchwork default biomes remain unaffected by curriculum-only environments.
    plan = patchwork_plan(Config(64, 16, 64), 3)
    assert {r.biome for r in plan}.isdisjoint({"flat_forage", "flat_distractors"})
    # Even a minimal 4x4x4 grid leaves at least one safe spawn cell.
    for name in ("flat_forage", "flat_distractors"):
        tiny = build_environment_cells(name, Config(4, 4, 4), chem, 0)
        assert len(spawn_pos(tiny, chem, 1)) == 1


@pytest.mark.parametrize("side", [32, 128])
def test_sinkholes_hold_a_body_and_leave_level_ground_to_walk_on(chem, side) -> None:
    rock, water, air = (chem.names.index(n) for n in ("rock", "water", "air"))
    at_wall = 0
    for seed in range(3):
        cells = build_environment_cells("sinkholes", Config(side, 16, side), chem, seed)
        material = np.asarray(cells.material)[1:-1, :, 1:-1]
        holes = material[:, 2] == water
        assert holes.mean() == pytest.approx(0.06, abs=0.005)
        assert np.isin(material[:, 5], [chem.names.index(n) for n in FOOD]).mean() == pytest.approx(0.03, abs=0.002)
        # Each hole is three cells deep, and rock on all sides stops a body that climbs or digs.
        assert (material[:, 3:6].transpose(0, 2, 1)[holes] == air).all()
        padded = np.pad(holes, 1)
        shifts = [np.roll(padded, (dx, dz), axis=(0, 1)) for dx in (-1, 0, 1) for dz in (-1, 0, 1)]
        rim = np.logical_or.reduce(shifts)[1:-1, 1:-1] & ~holes
        assert (material[:, 1:5].transpose(0, 2, 1)[rim] == rock).all()
        assert (material[:, 4][~holes] != air).all()
        assert not any(holes[x - 1, z - 1] for x, _y, z in spawn_pos(cells, chem, 4))
        at_wall += holes[[0, -1]].sum() + holes[:, [0, -1]].sum()
    # Without holes at the outer walls, an agent could circle the world safely and never look.
    assert at_wall > 0
