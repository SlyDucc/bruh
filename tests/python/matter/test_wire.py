"""Tests for the wired default passes (ADR 0012).

The scenario is an 8 by 8 by 8 grid of mostly air with a rock block and a few water cells, all at 20 degrees. No cell
burns, no material emits, and no pair of placed materials reacts, so no pass can change a material count. The
geothermal bottom row warms the lowest shell to 30 degrees, far from the water phase thresholds at 0 and 100. A
single native call and separate ticks must give bit-equal results.
"""

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick, run_ticks

_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound", "moisture")


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog()


def _initial(chem: Chemistry) -> Cells:
    """Return an 8 by 8 by 8 world: air, a rock block, and water at 20 degrees."""
    cells = initial_cells(Config(8, 8, 8), chem)
    material = cells.material.clone()
    rock = chem.names.index("rock")
    water = chem.names.index("water")
    for x in (2, 3):
        for z in (2, 3):
            material[x, 1, z] = rock
            material[x, 2, z] = rock
            material[x, 4, z] = water
    material[5, 3, 5] = water
    material[5, 2, 5] = water
    return cells.replace(
        material=material,
        temp=torch.full_like(cells.temp, 20.0),
    )


def _count(cells: Cells, chem: Chemistry, name: str) -> int:
    """Return how many cells hold the named material."""
    return int((cells.material == chem.names.index(name)).sum())


def test_default_passes_wire(chem: Chemistry) -> None:
    """The native default passes conserve counts and keep the fields finite."""
    assert DEFAULT_PASSES == ("move", "support", "react", "heat", "fire", "charge", "life", "fields", "moisture")
    cells = _initial(chem)
    key = rng.key(7)
    eager = run_ticks(cells, chem, key, 0, 8)
    for name in ("bedrock", "air", "rock", "water"):
        assert _count(eager, chem, name) == _count(cells, chem, name)
    for field in ("temp", "odor", "sound"):
        assert bool(torch.all(torch.isfinite(getattr(eager, field).to(torch.float32))))
    for _ in range(2):
        replayed = run_ticks(cells, chem, key, 0, 8, passes=DEFAULT_PASSES)
        for field in _FIELDS:
            assert torch.equal(getattr(replayed, field), getattr(eager, field)), field


@pytest.mark.parametrize("count", [2, 8, 16])
def test_tick_range_accepts_nonzero_start(chem: Chemistry, count: int) -> None:
    cells = _initial(chem)
    key = rng.key(7)
    expected = cells
    for tick in range(5, 5 + count):
        expected = run_tick(expected, chem, key, tick, rates=DEFAULT_PASS_RATES)
    actual = run_ticks(cells, chem, key, 5, count, rates=DEFAULT_PASS_RATES)
    for field in _FIELDS:
        assert torch.equal(getattr(actual, field), getattr(expected, field)), field


def test_pass_rates_schedule(chem: Chemistry) -> None:
    """Default rates run life once in eight ticks, with repeatable results."""
    assert DEFAULT_PASS_RATES == (1, 1, 2, 2, 2, 2, 8, 2, 8)
    assert len(DEFAULT_PASS_RATES) == len(DEFAULT_PASSES)
    cells = _initial(chem)
    key = rng.key(7)
    eager = run_ticks(cells, chem, key, 0, 8, rates=DEFAULT_PASS_RATES)
    again = run_ticks(cells, chem, key, 0, 8, rates=DEFAULT_PASS_RATES)
    for name in ("bedrock", "air", "rock", "water"):
        assert _count(eager, chem, name) == _count(cells, chem, name)
    assert int(eager.age.max()) == 1
    for field in _FIELDS:
        assert torch.equal(getattr(eager, field), getattr(again, field)), field
