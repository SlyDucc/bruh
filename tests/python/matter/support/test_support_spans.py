"""Tests for support-pass spans and breaks (ADR 0012, slice 9a)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _support_helpers import _cells, _coords_of, _mat, _pillar, _support

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.passes.support import support_pass
from evolutionary_neural_networks.matter.step import run_ticks
from evolutionary_neural_networks.scenarios.tasks.ecosystem import build_ecosystem_cells

pytestmark = pytest.mark.xdist_group("passes")


@pytest.fixture(scope="module")
def support_jit(chem: Chemistry):
    """Return support_pass jitted once per shape for the non-canonical scenes below."""
    return jax.jit(lambda c, k, ph: support_pass(c, chem, k, ph))


def test_vertical_wood_pillar_holds(chem: Chemistry, canonical_pass_jits) -> None:
    """A wood pillar at `(3, y, 3)` holds via the interior floor alone (canonical 8-cube, round 3 S1)."""
    cells = _support(_cells(chem, _pillar(3, 3, "wood"), size=(8, 8, 8)), canonical_pass_jits["support"])
    for y in (1, 2, 3):
        assert _mat(cells, chem, (3, y, 3)) == "wood"


def test_wood_cantilever_holds_three_breaks_at_fourth(chem: Chemistry, support_jit) -> None:
    """Wood span 3: three cantilever cells hold, the fourth breaks to ash.

    Round 3 S1 keeps the 12-wide grid (module jit): on an 8-cube
    the break cell would sit beside shell ground and hold.
    """
    placements = _pillar(3, 4, "wood")
    for x in (4, 5, 6, 7):
        placements[(x, 3, 4)] = "wood"
    cells = _support(_cells(chem, placements), support_jit)
    for x in (4, 5, 6):
        assert _mat(cells, chem, (x, 3, 4)) == "wood"
    assert _mat(cells, chem, (7, 3, 4)) == "ash"


def test_wood_roof_spans_six_and_breaks_at_seven(chem: Chemistry, support_jit) -> None:
    """A two-pillar wood roof holds a six-cell gap and breaks mid-gap at seven.

    Round 3 S1 keeps the 12-wide grid (module jit): a seven-cell gap fits no canonical 8-cube interior.
    """
    placements = {**_pillar(2, 9, "wood"), **_pillar(9, 9, "wood")}
    for x in range(3, 9):
        placements[(x, 3, 9)] = "wood"
    cells = _support(_cells(chem, placements), support_jit)
    assert all(_mat(cells, chem, (x, 3, 9)) == "wood" for x in range(3, 9))

    placements = {**_pillar(2, 9, "wood"), **_pillar(10, 9, "wood")}
    for x in range(3, 10):
        placements[(x, 3, 9)] = "wood"
    cells = _support(_cells(chem, placements), support_jit)
    assert _mat(cells, chem, (6, 3, 9)) == "ash"
    assert _mat(cells, chem, (5, 3, 9)) == "wood" and _mat(cells, chem, (7, 3, 9)) == "wood"


def test_support_exact_alternating_staircase_and_downward_steps(chem: Chemistry, support_jit) -> None:
    """Exact span-3 distances: alternating up/side stairs and a downward hook.

    Upward steps cost 0, side/down cost 1: the staircase
    (3,3,4)->(3,4,4)->(4,4,4)->(4,5,4)->(5,5,4)->(5,6,4) off the
    pillar top (2,3,4) reaches distance 3 and holds; one more step
    to (6,6,4) reaches 4 and breaks. The hook (3,6,4)->(4,6,4)->
    (4,5,4) reaches 3 and holds; (4,4,4) reaches 4 and breaks.
    Round 3 S1 keeps the 12 by 10 by 12 grid (module jit): on an
    8-cube the y=6 hook cells would gain a top-shell shortcut.
    """
    placements = _pillar(2, 4, "wood", top=3)
    staircase = [(3, 3, 4), (3, 4, 4), (4, 4, 4), (4, 5, 4), (5, 5, 4), (5, 6, 4)]
    for coord in staircase:
        placements[coord] = "wood"
    cells = _support(_cells(chem, placements), support_jit)
    for coord in staircase:
        assert _mat(cells, chem, coord) == "wood", coord

    placements[(6, 6, 4)] = "wood"
    cells = _support(_cells(chem, placements), support_jit)
    for coord in staircase:
        assert _mat(cells, chem, coord) == "wood", coord
    assert _mat(cells, chem, (6, 6, 4)) == "ash"

    placements = _pillar(2, 4, "wood", top=6)
    for coord in ((3, 6, 4), (4, 6, 4), (4, 5, 4), (4, 4, 4)):
        placements[coord] = "wood"
    cells = _support(_cells(chem, placements), support_jit)
    assert _mat(cells, chem, (3, 6, 4)) == "wood"
    assert _mat(cells, chem, (4, 6, 4)) == "wood"
    assert _mat(cells, chem, (4, 5, 4)) == "wood"
    assert _mat(cells, chem, (4, 4, 4)) == "ash"


def test_brick_cantilever_breaks_beyond_span_two_to_clay(chem: Chemistry, canonical_pass_jits) -> None:
    """Brick span 2 holds two cells; the third breaks into clay powder.

    Canonical 8-cube (round 3 S1): pillar at x=2 keeps the x=5 break cell clear of shell ground.
    """
    placements = _pillar(2, 3, "brick")
    for x in (3, 4, 5):
        placements[(x, 3, 3)] = "brick"
    cells = _support(_cells(chem, placements, size=(8, 8, 8)), canonical_pass_jits["support"])
    assert _mat(cells, chem, (3, 3, 3)) == "brick" and _mat(cells, chem, (4, 3, 3)) == "brick"
    assert _mat(cells, chem, (5, 3, 3)) == "clay"


def test_floating_glass_breaks_to_sand(chem: Chemistry, canonical_pass_jits) -> None:
    """Unsupported glass (span 1, no ground contact) breaks into sand."""
    cells = _support(_cells(chem, {(4, 5, 4): "glass"}, size=(8, 8, 8)), canonical_pass_jits["support"])
    assert _mat(cells, chem, (4, 5, 4)) == "sand"


def _wood_before_after(chem: Chemistry, seed: int, grid: Config, run):
    """Return wood counts before/after one support pass, plus the seeded cells."""
    cells = build_ecosystem_cells(grid, chem, seed)
    count = lambda c: int((np.asarray(c.material) == chem.names.index("wood")).sum())  # noqa: E731
    return count(cells), count(_support(cells, run)), cells


def test_ecosystem_wood_survives_support_pass(chem: Chemistry, support_jit) -> None:
    """Seed 0 tiny grid: support breaks no wood (shrunk, mail 344; module jit, round 3 S1)."""
    before, after, _cells = _wood_before_after(chem, 0, Config(12, 10, 12), support_jit)
    assert after == before


@pytest.mark.slow
def test_ecosystem_wood_survives_support_pass_all_seeds(chem: Chemistry, support_jit) -> None:
    """Seeds 0..3 full grid stay wood-safe, and the fire pocket still burns.
    Fast sibling: test_ecosystem_wood_survives_support_pass (default seed 0).
    """
    for seed in range(4):
        before, after, _cells = _wood_before_after(chem, seed, Config(16, 12, 16), support_jit)
        assert after == before, seed
    seed0 = _wood_before_after(chem, 0, Config(16, 12, 16), support_jit)[2]
    rolled = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 50))(seed0, jax.random.PRNGKey(0))
    assert len(_coords_of(rolled, chem, "fire")) + len(_coords_of(rolled, chem, "ash")) > 0


def test_unsupported_solid_breaks_at_span(chem: Chemistry, support_jit) -> None:
    """Beyond span: break-default solids break, fall-default solids fall.

    Wood (span 3, break): distance 4 from the grounded pillar
    becomes ash; distances 1..3 stay. Rock (span 2, fall): the
    distance-3 cell over air drops 1 per tick to the floor shell.
    """
    placements = _pillar(3, 4, "wood")
    for x in (4, 5, 6, 7):
        placements[(x, 3, 4)] = "wood"
    cells = _support(_cells(chem, placements), support_jit)
    for x in (4, 5, 6):
        assert _mat(cells, chem, (x, 3, 4)) == "wood"
    assert _mat(cells, chem, (7, 3, 4)) == "ash"

    placements = _pillar(3, 4, "rock")
    for x in (4, 5, 6):
        placements[(x, 3, 4)] = "rock"
    cells = _cells(chem, placements)
    cells = _support(cells, support_jit)
    assert _mat(cells, chem, (4, 3, 4)) == "rock" and _mat(cells, chem, (5, 3, 4)) == "rock"
    assert _mat(cells, chem, (6, 3, 4)) == "air" and _mat(cells, chem, (6, 2, 4)) == "rock"
    cells = _support(cells, support_jit)
    assert _mat(cells, chem, (6, 2, 4)) == "air" and _mat(cells, chem, (6, 1, 4)) == "rock"
    cells = _support(cells, support_jit)
    assert _mat(cells, chem, (6, 1, 4)) == "rock" and _mat(cells, chem, (6, 3, 4)) == "air"


def test_rock_bridge_span2_holds_and_span3_middle_falls(chem: Chemistry, support_jit) -> None:
    """A span-2 rock bridge holds; a span-3 bridge loses only its middle cell.

    Pillars at `x=2` and `x=7` carry bridge `x=3..6` at `y=3` (max
    distance 2, equal to rock span), so nothing moves. Pillars at
    `x=2` and `x=8` stretch it to `x=3..7`; the middle `x=5` drops,
    `x=3, 4, 6, 7` stay. Round 3 S1 keeps the 12-wide grid (the
    five-cell gap fits no off-shell 8-cube layout).
    """
    placements = {**_pillar(2, 5, "rock"), **_pillar(7, 5, "rock")}
    for x in range(3, 7):
        placements[(x, 3, 5)] = "rock"
    cells = _support(_cells(chem, placements), support_jit)
    assert all(_mat(cells, chem, (x, 3, 5)) == "rock" for x in range(3, 7))

    placements = {**_pillar(2, 5, "rock"), **_pillar(8, 5, "rock")}
    for x in range(3, 8):
        placements[(x, 3, 5)] = "rock"
    cells = _support(_cells(chem, placements), support_jit)
    assert _mat(cells, chem, (5, 3, 5)) == "air" and _mat(cells, chem, (5, 2, 5)) == "rock"
    for x in (3, 4, 6, 7):
        assert _mat(cells, chem, (x, 3, 5)) == "rock", x
    cells = _support(_support(cells, support_jit), support_jit)
    assert _mat(cells, chem, (5, 1, 5)) == "rock"
    for x in (3, 4, 6, 7):
        assert _mat(cells, chem, (x, 3, 5)) == "rock", x


def test_building_and_stepup_placed_bricks_stay_supported(chem: Chemistry, support_jit) -> None:
    """Scenario bricks stay brick under `support_pass` through repeated runs,
    including bricks on the step-up apron and in the building breach. Builder
    minimum grids (mail 369): step-up 12x10x12, building 14x8x14.
    """
    from evolutionary_neural_networks.scenarios.tasks.building import build_building_cells
    from evolutionary_neural_networks.scenarios.tasks.step_up import build_step_up_cells

    cells, _spawn, meta = build_step_up_cells(Config(12, 10, 12), chem, 42, side=0)
    bricks_before = _coords_of(cells, chem, "brick")
    assert bricks_before
    supported = _support(_support(cells, support_jit), support_jit)
    assert _coords_of(supported, chem, "brick") == bricks_before

    apron_x, apron_z = (int(v) for v in np.argwhere(meta["apron_mask"])[0])
    assert _mat(cells, chem, (apron_x, 2, apron_z)) == "soil"
    material = np.array(cells.material)
    material[apron_x, 3, apron_z] = chem.names.index("brick")
    placed = _support(_support(cells.replace(material=jnp.asarray(material, jnp.uint8)), support_jit), support_jit)
    assert _mat(placed, chem, (apron_x, 3, apron_z)) == "brick"
    assert len(_coords_of(placed, chem, "brick")) == len(bricks_before) + 1

    cells, _spawn, meta = build_building_cells(Config(14, 8, 14), chem, 42, side=0)
    bricks_before = _coords_of(cells, chem, "brick")
    assert bricks_before
    supported = _support(_support(cells, support_jit), support_jit)
    assert _coords_of(supported, chem, "brick") == bricks_before

    breach_x, breach_z = (int(v) for v in np.argwhere(meta["breach_mask"])[0])
    assert _mat(cells, chem, (breach_x, 2, breach_z)) == "rock"
    material = np.array(cells.material)
    material[breach_x, 3, breach_z] = chem.names.index("brick")
    placed = _support(_support(cells.replace(material=jnp.asarray(material, jnp.uint8)), support_jit), support_jit)
    assert _mat(placed, chem, (breach_x, 3, breach_z)) == "brick"
    assert len(_coords_of(placed, chem, "brick")) == len(bricks_before) + 1
