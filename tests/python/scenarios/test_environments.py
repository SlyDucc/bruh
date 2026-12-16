"""Check the ADR 0024 environment types: determinism, shell, food, spawn room, and the per-seed mix."""

from __future__ import annotations

import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.environments import (
    ENVIRONMENTS,
    build_environment_cells,
    environment_for_seed,
    parse_mix,
    patchwork_plan,
    region_bounds,
)
from evolutionary_neural_networks.scenarios.foraging_eval import spawn_pos
from evolutionary_neural_networks.scenarios.tasks.ecosystem import build_ecosystem_cells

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
    """Each type keeps its shell, holds food, leaves spawn room for 4 agents, and repeats per seed."""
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
