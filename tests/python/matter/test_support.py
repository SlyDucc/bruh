"""Tests for the support pass (ADR 0012, slice 9a): spans, breaks, and intact solids."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.support import support_pass

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _cells(chem: Chemistry, placements: dict) -> Cells:
    """Return initial cells on a 12 by 10 by 12 grid with named materials placed."""
    cells = initial_cells(Config(12, 10, 12), chem)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    return cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)


def _support(cells: Cells, chem: Chemistry) -> Cells:
    """Run one jitted support pass."""
    fn = jax.jit(lambda c: support_pass(c, chem, jax.random.PRNGKey(0), 0))
    return fn(cells)


def _mat(cells: Cells, chem: Chemistry, coord) -> str:
    """Return the material name at one cell."""
    return chem.names[int(cells.material[coord])]


def _pillar(x: int, z: int, name: str, top: int = 3) -> dict:
    """Return placements for a pillar standing on the bedrock floor."""
    return {(x, y, z): name for y in range(1, top + 1)}


def test_vertical_wood_pillar_holds(chem: Chemistry) -> None:
    """A wood pillar standing on the floor is fully supported."""
    cells = _support(_cells(chem, _pillar(3, 4, "wood")), chem)
    for y in (1, 2, 3):
        assert _mat(cells, chem, (3, y, 4)) == "wood"


def test_wood_cantilever_holds_three_breaks_at_fourth(chem: Chemistry) -> None:
    """Wood span 3: three cantilever cells hold, the fourth breaks to ash."""
    placements = _pillar(3, 4, "wood")
    for x in (4, 5, 6, 7):
        placements[(x, 3, 4)] = "wood"
    cells = _support(_cells(chem, placements), chem)
    for x in (4, 5, 6):
        assert _mat(cells, chem, (x, 3, 4)) == "wood"
    assert _mat(cells, chem, (7, 3, 4)) == "ash"


def test_wood_roof_spans_six_and_breaks_at_seven(chem: Chemistry) -> None:
    """A two-pillar wood roof holds a six-cell gap and breaks mid-gap at seven."""
    placements = {**_pillar(2, 9, "wood"), **_pillar(9, 9, "wood")}
    for x in range(3, 9):
        placements[(x, 3, 9)] = "wood"
    cells = _support(_cells(chem, placements), chem)
    assert all(_mat(cells, chem, (x, 3, 9)) == "wood" for x in range(3, 9))

    placements = {**_pillar(2, 9, "wood"), **_pillar(10, 9, "wood")}
    for x in range(3, 10):
        placements[(x, 3, 9)] = "wood"
    cells = _support(_cells(chem, placements), chem)
    assert _mat(cells, chem, (6, 3, 9)) == "ash"
    assert _mat(cells, chem, (5, 3, 9)) == "wood" and _mat(cells, chem, (7, 3, 9)) == "wood"


def test_support_exact_alternating_staircase_and_downward_steps(chem: Chemistry) -> None:
    """Exact span-3 distances: alternating up/side stairs and a downward hook.

    Upward steps cost 0 and side or downward steps cost 1, so the
    staircase (3,3,4)->(3,4,4)->(4,4,4)->(4,5,4)->(5,5,4)->(5,6,4)
    off the pillar top at (2,3,4) reaches distance 3 and holds,
    while one more side step to (6,6,4) reaches distance 4 and
    breaks to ash. The hook (3,6,4)->(4,6,4)->(4,5,4) also reaches
    distance 3 and holds; the next downward cell (4,4,4) reaches
    distance 4 and breaks to ash. The staircase sits on a pillar
    top, above the floor shell, so no step is grounded by the
    shell itself.
    """
    placements = _pillar(2, 4, "wood", top=3)
    staircase = [(3, 3, 4), (3, 4, 4), (4, 4, 4), (4, 5, 4), (5, 5, 4), (5, 6, 4)]
    for coord in staircase:
        placements[coord] = "wood"
    cells = _support(_cells(chem, placements), chem)
    for coord in staircase:
        assert _mat(cells, chem, coord) == "wood", coord

    placements[(6, 6, 4)] = "wood"
    cells = _support(_cells(chem, placements), chem)
    for coord in staircase:
        assert _mat(cells, chem, coord) == "wood", coord
    assert _mat(cells, chem, (6, 6, 4)) == "ash"

    placements = _pillar(2, 4, "wood", top=6)
    for coord in ((3, 6, 4), (4, 6, 4), (4, 5, 4), (4, 4, 4)):
        placements[coord] = "wood"
    cells = _support(_cells(chem, placements), chem)
    assert _mat(cells, chem, (3, 6, 4)) == "wood"
    assert _mat(cells, chem, (4, 6, 4)) == "wood"
    assert _mat(cells, chem, (4, 5, 4)) == "wood"
    assert _mat(cells, chem, (4, 4, 4)) == "ash"


def test_brick_cantilever_breaks_beyond_span_two_to_clay(chem: Chemistry) -> None:
    """Brick span 2 holds two cells; the third breaks into clay powder."""
    placements = _pillar(3, 6, "brick")
    for x in (4, 5, 6):
        placements[(x, 3, 6)] = "brick"
    cells = _support(_cells(chem, placements), chem)
    assert _mat(cells, chem, (4, 3, 6)) == "brick" and _mat(cells, chem, (5, 3, 6)) == "brick"
    assert _mat(cells, chem, (6, 3, 6)) == "clay"


def test_floating_glass_breaks_to_sand(chem: Chemistry) -> None:
    """Unsupported glass (span 1, no ground contact) breaks into sand."""
    cells = _support(_cells(chem, {(8, 5, 8): "glass"}), chem)
    assert _mat(cells, chem, (8, 5, 8)) == "sand"


def test_rock_plant_and_powder_never_break(chem: Chemistry) -> None:
    """Materials without break_into stay intact; powder is always ground."""
    placements = {(8, 5, 2): "rock", (2, 5, 8): "plant", (8, 6, 6): "clay"}
    cells = _support(_cells(chem, placements), chem)
    assert _mat(cells, chem, (8, 5, 2)) == "rock"
    assert _mat(cells, chem, (2, 5, 8)) == "plant"
    assert _mat(cells, chem, (8, 6, 6)) == "clay"


def test_ecosystem_wood_survives_support_pass(chem: Chemistry) -> None:
    """The generator grounds the fire overhang; support breaks no wood on seeds 0..3."""
    from evolutionary_neural_networks.matter.step import run_ticks
    from evolutionary_neural_networks.scenarios.ecosystem import build_ecosystem_cells

    wood_id = chem.names.index("wood")
    for seed in range(4):
        cells = build_ecosystem_cells(Config(16, 12, 16), chem, seed)
        before = int((np.asarray(cells.material) == wood_id).sum())
        supported = _support(cells, chem)
        after = int((np.asarray(supported.material) == wood_id).sum())
        assert after == before, seed
    # The fire pocket next to the wood still burns in a short rollout.
    cells = build_ecosystem_cells(Config(16, 12, 16), chem, 0)
    rolled = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 50))(cells, jax.random.PRNGKey(0))
    fire_or_ash = int(
        (
            (np.asarray(rolled.material) == chem.names.index("fire"))
            | (np.asarray(rolled.material) == chem.names.index("ash"))
        ).sum()
    )
    assert fire_or_ash > 0
