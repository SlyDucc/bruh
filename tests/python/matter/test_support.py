"""Tests for the support pass (ADR 0012, slice 9a): spans, breaks, and intact solids."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.support import support_pass

pytestmark = pytest.mark.uncompiled

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _cells(chem: Chemistry, placements: dict, size: tuple[int, int, int] = (12, 10, 12)) -> Cells:
    """Return initial cells on the given grid (default 12 by 10 by 12) with named materials placed."""
    cells = initial_cells(Config(*size), chem)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    return cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)


def _support(cells: Cells, chem: Chemistry) -> Cells:
    """Run one eager support pass (uncompiled under the module marker)."""
    return support_pass(cells, chem, jax.random.PRNGKey(0), 0)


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
    """Fall-default solids drop intact and never break; powder stays put.

    Floating rock and plant (both fall by default, no `break_into`)
    each drop 1 cell per support run while remaining rock and
    plant; the clay powder cell is ground and untouched. The move
    pass is not involved here, so the powder does not slide.
    """
    placements = {(8, 5, 2): "rock", (2, 5, 8): "plant", (8, 6, 6): "clay"}
    cells = _support(_cells(chem, placements), chem)
    assert _mat(cells, chem, (8, 4, 2)) == "rock" and _mat(cells, chem, (8, 5, 2)) == "air"
    assert _mat(cells, chem, (2, 4, 8)) == "plant" and _mat(cells, chem, (2, 5, 8)) == "air"
    assert _mat(cells, chem, (8, 6, 6)) == "clay"
    cells = _support(cells, chem)
    assert _mat(cells, chem, (8, 3, 2)) == "rock" and _mat(cells, chem, (2, 3, 8)) == "plant"
    assert _mat(cells, chem, (8, 6, 6)) == "clay"
    assert len(_coords_of(cells, chem, "rock")) == 1 and len(_coords_of(cells, chem, "plant")) == 1


def test_ecosystem_wood_survives_support_pass(chem: Chemistry) -> None:
    """Seed 0 on a tiny grid: support breaks no wood (shrunk per mail 344).

    The seeds 0..3 plus rollout version is the slow sibling below.
    """
    from evolutionary_neural_networks.scenarios.ecosystem import build_ecosystem_cells

    wood_id = chem.names.index("wood")
    cells = build_ecosystem_cells(Config(12, 10, 12), chem, 0)
    before = int((np.asarray(cells.material) == wood_id).sum())
    supported = _support(cells, chem)
    after = int((np.asarray(supported.material) == wood_id).sum())
    assert after == before


@pytest.mark.slow
def test_ecosystem_wood_survives_support_pass_all_seeds(chem: Chemistry) -> None:
    """Seeds 0..3 on the full grid stay wood-safe, and the fire pocket burns."""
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


def _centroid_y(cells: Cells, chem: Chemistry, name: str) -> float:
    """Return the mean y of cells holding material `name`."""
    ys = np.nonzero(np.asarray(cells.material) == chem.names.index(name))[1]
    return float(ys.mean())


def _coords_of(cells: Cells, chem: Chemistry, name: str) -> set:
    """Return the set of (x, y, z) coordinates holding material `name`."""
    coords = np.argwhere(np.asarray(cells.material) == chem.names.index(name))
    return {tuple(int(v) for v in coord) for coord in coords}


def test_wide_slab_falls_as_rigid_sequence(chem: Chemistry) -> None:
    """A floating rock slab wider than span falls intact, 1 cell per support tick.

    Contract (brief 243, mail 245): an unsupported fall-default solid
    (rock, span 2, no break_into) drops straight down as a connected
    shape on every support_pass run, keeps every cell (no breaking,
    no shearing), and stops permanently once it rests on the floor
    shell. The final support rate in step.py is an implementation
    choice (mail 245 rate ladder), so this test pins descent per
    support_pass run, not per scheduled tick.
    """
    placements = {(x, y, 5): "rock" for x in range(3, 9) for y in (6, 7)}
    cells = _cells(chem, placements)
    start = _coords_of(cells, chem, "rock")
    assert len(start) == 12
    # Six cells of air below the slab bottom (y=6) down to the floor shell (y=0).
    expected_centroids = [5.5, 4.5, 3.5, 2.5, 1.5, 1.5, 1.5]
    for tick, expected in enumerate(expected_centroids, start=1):
        cells = _support(cells, chem)
        assert _centroid_y(cells, chem, "rock") == expected, f"tick {tick}"
        rested = {(x, y - min(tick, 5), z) for (x, y, z) in start}
        assert _coords_of(cells, chem, "rock") == rested, f"tick {tick}: slab shape changed"


def test_unsupported_solid_breaks_at_span(chem: Chemistry) -> None:
    """Beyond span: break-default solids break, fall-default solids fall.

    Wood (span 3, unsupported='break'): the cell at distance 4 from
    the grounded pillar becomes ash; cells at distance 1..3 stay.
    Rock (span 2, fall by default): the cell at distance 3 with air
    below stays rock and drops 1 cell per support tick until it
    rests on the floor shell, where it stays (no oscillation).
    """
    placements = _pillar(3, 4, "wood")
    for x in (4, 5, 6, 7):
        placements[(x, 3, 4)] = "wood"
    cells = _support(_cells(chem, placements), chem)
    for x in (4, 5, 6):
        assert _mat(cells, chem, (x, 3, 4)) == "wood"
    assert _mat(cells, chem, (7, 3, 4)) == "ash"

    placements = _pillar(3, 4, "rock")
    for x in (4, 5, 6):
        placements[(x, 3, 4)] = "rock"
    cells = _cells(chem, placements)
    cells = _support(cells, chem)
    assert _mat(cells, chem, (4, 3, 4)) == "rock" and _mat(cells, chem, (5, 3, 4)) == "rock"
    assert _mat(cells, chem, (6, 3, 4)) == "air" and _mat(cells, chem, (6, 2, 4)) == "rock"
    cells = _support(cells, chem)
    assert _mat(cells, chem, (6, 2, 4)) == "air" and _mat(cells, chem, (6, 1, 4)) == "rock"
    cells = _support(cells, chem)
    assert _mat(cells, chem, (6, 1, 4)) == "rock" and _mat(cells, chem, (6, 3, 4)) == "air"


@pytest.mark.slow
def test_pc_off_rotation_does_not_block_fall(chem: Chemistry) -> None:
    """A PC-off body beside a falling slab never changes the descent.

    The body runs a GrowingBrain genome with predictive coding
    ablated off (`pc_off`) and is rotated through all four facings.
    support_pass is Layer 3 and never reads bodies or brains, so the
    slab must descend exactly 1 cell per physics tick for every
    facing. Pass rates are disabled here (one support run per tick)
    because the shipped support rate is chosen by the mail 245
    ladder; this pins descent per support run, invariant to facing.
    Slow tier per mail 344; the fast sibling is
    test_wide_slab_falls_as_rigid_sequence in this file.
    """
    from evolutionary_neural_networks.brains.growing import GrowingBrain, pc_off
    from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
    from evolutionary_neural_networks.scenarios.sandbox_presets import matter_brain_config
    from evolutionary_neural_networks.scenarios.scripted_tasks import batched_params

    placements = {(x, y, 5): "rock" for x in range(3, 9) for y in (6, 7)}
    cells = _cells(chem, placements)
    brain = GrowingBrain(matter_brain_config())
    carry = brain.initialize_carry(jax.random.PRNGKey(0), None)
    genomes = batched_params(pc_off(brain.init(jax.random.PRNGKey(1), carry, None)), 1)
    cfg = WorldConfig(grid=Config(12, 10, 12), max_agents=1, physics_ticks=1, use_pass_rates=False)
    step = jax.jit(lambda s, g: step_world(s, g, chem, brain, cfg))
    sequences = []
    for facing in range(4):
        state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=jnp.asarray([[2, 1, 5]]), cells=cells)
        state = state.replace(bodies=state.bodies.replace(facing=jnp.asarray([facing], jnp.int32)))
        centroids = []
        for _step in range(3):
            state, _metrics = step(state, genomes)
            centroids.append(_centroid_y(state.cells, chem, "rock"))
        sequences.append(centroids)
    assert sequences[0] == [5.5, 4.5, 3.5]
    assert all(sequence == sequences[0] for sequence in sequences[1:])


def test_lone_rock_falls_to_floor_preserving_payloads(chem: Chemistry) -> None:
    """A lone rock drops 1 cell per support run to the floor, payloads intact.

    The rock starts at `(5, 6, 5)` carrying temp 123, charge 7,
    age 11, and burn 3. Each support run moves it down exactly one
    cell with every payload value travelling along; `light` stays
    at its grid position. Once it rests at `(5, 1, 5)` on the floor
    shell it stays there on further runs (no oscillation).
    """
    cells = _cells(chem, {(5, 6, 5): "rock"})
    temp = np.array(cells.temp)
    temp[5, 6, 5] = np.float32(123.0)
    charge = np.array(cells.charge)
    charge[5, 6, 5] = 7
    burn = np.array(cells.burn)
    burn[5, 6, 5] = 3
    age = np.array(cells.age)
    age[5, 6, 5] = 11
    light = np.array(cells.light)
    light[5, 6, 5] = np.float32(5.0)
    cells = cells.replace(
        temp=jnp.asarray(temp),
        charge=jnp.asarray(charge),
        burn=jnp.asarray(burn),
        age=jnp.asarray(age),
        light=jnp.asarray(light),
    )
    for expected_y in (5, 4, 3, 2, 1, 1, 1):
        cells = _support(cells, chem)
        assert _coords_of(cells, chem, "rock") == {(5, expected_y, 5)}, expected_y
        assert float(cells.temp[5, expected_y, 5]) == 123.0
        assert int(cells.charge[5, expected_y, 5]) == 7
        assert int(cells.burn[5, expected_y, 5]) == 3
        assert int(cells.age[5, expected_y, 5]) == 11
    assert float(cells.light[5, 6, 5]) == 5.0 and float(cells.light[5, 1, 5]) == 0.0


def test_rock_bridge_span2_holds_and_span3_middle_falls(chem: Chemistry) -> None:
    """A span-2 rock bridge holds; a span-3 bridge loses only its middle cell.

    Pillars at `x=2` and `x=7` carry bridge cells `x=3..6` at
    `y=3` (max support distance 2, equal to rock span), so nothing
    moves. Pillars at `x=2` and `x=8` stretch the bridge to
    `x=3..7`; the middle cell `x=5` sits at distance 3 and drops
    straight down, while `x=3, 4, 6, 7` stay intact at `y=3`.
    """
    placements = {**_pillar(2, 5, "rock"), **_pillar(7, 5, "rock")}
    for x in range(3, 7):
        placements[(x, 3, 5)] = "rock"
    cells = _support(_cells(chem, placements), chem)
    assert all(_mat(cells, chem, (x, 3, 5)) == "rock" for x in range(3, 7))

    placements = {**_pillar(2, 5, "rock"), **_pillar(8, 5, "rock")}
    for x in range(3, 8):
        placements[(x, 3, 5)] = "rock"
    cells = _support(_cells(chem, placements), chem)
    assert _mat(cells, chem, (5, 3, 5)) == "air" and _mat(cells, chem, (5, 2, 5)) == "rock"
    for x in (3, 4, 6, 7):
        assert _mat(cells, chem, (x, 3, 5)) == "rock", x
    cells = _support(_support(cells, chem), chem)
    assert _mat(cells, chem, (5, 1, 5)) == "rock"
    for x in (3, 4, 6, 7):
        assert _mat(cells, chem, (x, 3, 5)) == "rock", x


def test_floating_2x2x2_rock_cube_falls_intact_without_shearing(chem: Chemistry) -> None:
    """A floating 2x2x2 rock cube drops intact, 1 cell per support run.

    The cube at `y=5, 6` visits `y=4, 5`, then `y=3, 4`, then
    `y=2, 3`, then `y=1, 2`, with all 8 cells contiguous at every
    tick, and then stops cleanly on the floor shell.
    """
    placements = {(x, y, z): "rock" for x in (5, 6) for y in (5, 6) for z in (5, 6)}
    cells = _cells(chem, placements)
    start = _coords_of(cells, chem, "rock")
    assert len(start) == 8
    for tick in range(1, 7):
        cells = _support(cells, chem)
        drop = min(tick, 4)
        expected = {(x, y - drop, z) for (x, y, z) in start}
        assert _coords_of(cells, chem, "rock") == expected, f"tick {tick}"


def test_rock_on_sand_pile_sinks_when_sand_flows(chem: Chemistry) -> None:
    """A rock on a sand pile follows the sand down as it slides away.

    Two sand cells sit on the edge of a rock ledge (`y=1, 2`,
    `x=2..5`) with the rock on top at `(5, 5, 5)`. Powder under
    the rock grounds it, so it holds until the move pass slides
    the sand off the ledge edge; then each support run drops the
    rock one cell after the sand. After 12 scheduled ticks
    (`DEFAULT_PASS_RATES`) the rock rests on the ledge top at
    `(5, 3, 5)`, directly below its start, with both sand cells
    gone from the column.
    """
    from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, run_ticks

    placements = {(x, y, 5): "rock" for x in range(2, 6) for y in (1, 2)}
    placements[(5, 3, 5)] = "sand"
    placements[(5, 4, 5)] = "sand"
    placements[(5, 5, 5)] = "rock"
    cells = _cells(chem, placements, size=(8, 8, 8))
    assert _mat(cells, chem, (5, 5, 5)) == "rock"
    # Eager ticks on the tiny grid (mail 346): no compile at all. The
    # production traced path is a scan with unroll=1 (step.py), so the
    # old 30 s compile was the eight pass bodies plus rate conds in
    # one tick graph, not a tick unroll in the test or in production.
    rolled = run_ticks(cells, chem, jax.random.PRNGKey(7), 0, 12, rates=DEFAULT_PASS_RATES)
    assert _mat(rolled, chem, (5, 3, 5)) == "rock"
    assert _mat(rolled, chem, (5, 4, 5)) == "air" and _mat(rolled, chem, (5, 5, 5)) == "air"
    assert len(_coords_of(rolled, chem, "sand")) == 2
    assert all(_mat(rolled, chem, (x, 2, 5)) == "rock" for x in range(2, 6))


def test_rock_sinks_in_water_while_ice_floats(chem: Chemistry) -> None:
    """Rock (2700) sinks through water (1000); ice (917) floats on it.

    The rock starts just above a five-cell water column and
    displaces one water cell above itself per support run until
    it rests on the floor shell. The ice starts in air above a
    three-cell water column, falls through the air, and stops on
    top of the water because water is denser than ice. Material
    counts stay exact throughout.
    """
    placements = {(5, y, 5): "water" for y in range(1, 6)}
    placements[(5, 6, 5)] = "rock"
    cells = _cells(chem, placements)
    for expected_y in (5, 4, 3, 2, 1, 1):
        cells = _support(cells, chem)
        assert _coords_of(cells, chem, "rock") == {(5, expected_y, 5)}, expected_y
        assert len(_coords_of(cells, chem, "water")) == 5
    assert _mat(cells, chem, (5, 6, 5)) == "water"

    placements = {(8, y, 8): "water" for y in range(1, 4)}
    placements[(8, 6, 8)] = "ice"
    cells = _cells(chem, placements)
    for expected_y in (5, 4, 4, 4):
        cells = _support(cells, chem)
        assert _coords_of(cells, chem, "ice") == {(8, expected_y, 8)}, expected_y
        assert len(_coords_of(cells, chem, "water")) == 3
    assert _mat(cells, chem, (8, 3, 8)) == "water" and _mat(cells, chem, (8, 5, 8)) == "air"


def test_support_fall_conserves_material_and_payload_multisets_and_matches_jit(chem: Chemistry) -> None:
    """Random fall-default grids conserve every payload multiset; jit equals eager.

    The interior is filled at random with fall-default solids,
    fluids, and powders (no `break` materials, whose transformation
    is pinned by the cantilever tests), each cell carrying random
    temp, charge, burn, and age. Three support runs must permute
    whole columns only: the sorted `(material, temp, charge, burn,
    age)` multiset is bit-identical before and after, and the
    jitted result equals the eager result in every field.
    """
    rng = np.random.default_rng(1234)
    cells = _cells(chem, {})
    names = ("rock", "metal", "ice", "plant", "fruit", "air", "water", "sand", "clay")
    ids = np.array([chem.names.index(name) for name in names], dtype=np.uint8)
    shape = np.asarray(cells.material).shape
    interior = tuple(slice(1, -1) for _ in shape)
    material = np.array(cells.material)
    material[interior] = rng.choice(ids, size=material[interior].shape)
    temp = np.array(cells.temp)
    temp[interior] = rng.choice(np.array([0.0, 20.0, 50.0, 100.0], dtype=np.float32), size=temp[interior].shape)
    charge = np.array(cells.charge)
    charge[interior] = rng.integers(-5, 6, size=charge[interior].shape)
    burn = np.array(cells.burn)
    burn[interior] = rng.integers(0, 4, size=burn[interior].shape)
    age = np.array(cells.age)
    age[interior] = rng.integers(0, 10, size=age[interior].shape)
    cells = cells.replace(
        material=jnp.asarray(material),
        temp=jnp.asarray(temp),
        charge=jnp.asarray(charge),
        burn=jnp.asarray(burn),
        age=jnp.asarray(age),
    )

    def multiset(c: Cells) -> list:
        """Return the sorted per-cell payload tuples of one grid."""
        return sorted(
            zip(
                np.asarray(c.material).ravel().tolist(),
                np.asarray(c.temp).astype(np.float32).ravel().tolist(),
                np.asarray(c.charge).ravel().tolist(),
                np.asarray(c.burn).ravel().tolist(),
                np.asarray(c.age).ravel().tolist(),
                strict=True,
            )
        )

    before = multiset(cells)
    eager = cells
    for _round in range(3):
        eager = support_pass(eager, chem, jax.random.PRNGKey(0), 0)
    jitted = cells
    for _round in range(3):
        jitted = _support(jitted, chem)
    assert multiset(eager) == before
    assert not np.array_equal(np.asarray(eager.material), material), "random grid produced no fall"
    for field in ("material", "temp", "charge", "burn", "age", "light", "odor", "sound"):
        np.testing.assert_array_equal(np.asarray(getattr(jitted, field)), np.asarray(getattr(eager, field)))


def test_falling_rock_landing_on_body_nudges_or_crushes(chem: Chemistry) -> None:
    """Via `step_world`: a lone landed rock nudges up; a cube crushes.

    `support_pass` is layer 3 and never reads bodies; `step_world`
    runs `resolve_burial` after physics. A lone rock falling into
    the body cell at `(5, 1, 5)` leaves air above, so the body
    nudges up onto it at `y=2` with health unchanged. A falling
    2x2x2 cube fills the cell above the body too, so the body
    stays trapped and takes exactly `crush_damage` (15) once.
    Pass rates are disabled (one support run per physics tick) so
    the landing tick is pinned independent of the scheduled rate,
    as in the PC-off test above. Assertions stop at the landing
    step, before the brain walks the nudged body onward.
    """
    from evolutionary_neural_networks.brains.growing import GrowingBrain, pc_off
    from evolutionary_neural_networks.matter.bodies import BodyConfig
    from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
    from evolutionary_neural_networks.scenarios.sandbox_presets import matter_brain_config
    from evolutionary_neural_networks.scenarios.scripted_tasks import batched_params

    brain = GrowingBrain(matter_brain_config())
    carry = brain.initialize_carry(jax.random.PRNGKey(0), None)
    genomes = batched_params(pc_off(brain.init(jax.random.PRNGKey(1), carry, None)), 1)
    cfg = WorldConfig(grid=Config(12, 10, 12), max_agents=1, physics_ticks=1, use_pass_rates=False)
    step = jax.jit(lambda s, g: step_world(s, g, chem, brain, cfg))

    def run_two_steps(placements: dict):
        """Run one body under falling rock for two world steps."""
        cells = _cells(chem, placements)
        state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=jnp.asarray([[5, 1, 5]]), cells=cells)
        health_before = float(np.asarray(state.bodies.health)[0])
        state, _metrics = step(state, genomes)
        mid = (np.asarray(state.bodies.pos).tolist(), _coords_of(state.cells, chem, "rock"))
        state, _metrics = step(state, genomes)
        return state, health_before, mid

    state, health_before, mid = run_two_steps({(5, 3, 5): "rock"})
    assert mid == ([[5, 1, 5]], {(5, 2, 5)})
    assert _coords_of(state.cells, chem, "rock") == {(5, 1, 5)}
    assert np.asarray(state.bodies.pos).tolist() == [[5, 2, 5]]
    assert float(np.asarray(state.bodies.health)[0]) == health_before

    cube = {(x, y, z): "rock" for x in (5, 6) for y in (3, 4) for z in (5, 6)}
    state, health_before, mid = run_two_steps(cube)
    assert mid[0] == [[5, 1, 5]]
    expected_cube = {(x, y, z) for x in (5, 6) for y in (1, 2) for z in (5, 6)}
    assert _coords_of(state.cells, chem, "rock") == expected_cube
    assert np.asarray(state.bodies.pos).tolist() == [[5, 1, 5]]
    assert float(np.asarray(state.bodies.health)[0]) == health_before - BodyConfig().crush_damage


def test_building_and_stepup_placed_bricks_stay_supported(chem: Chemistry) -> None:
    """Scenario bricks stay brick under `support_pass`: step-up floor and breach.

    Every brick the `build_step_up_cells` and `build_building_cells`
    builders place keeps its exact coordinates through repeated
    support runs. A brick placed on the step-up apron floor (`y=3`
    over soil) and a brick placed in the building breach (`y=3`
    over the rock sill, flanked by the east wall) likewise stay
    intact, so placed-brick scenarios neither break nor fall.
    """
    from evolutionary_neural_networks.scenarios.building import build_building_cells
    from evolutionary_neural_networks.scenarios.step_up import build_step_up_cells

    cells, _spawn, meta = build_step_up_cells(Config(12, 10, 12), chem, 42, side=0)
    bricks_before = _coords_of(cells, chem, "brick")
    assert bricks_before
    supported = _support(_support(cells, chem), chem)
    assert _coords_of(supported, chem, "brick") == bricks_before

    apron_x, apron_z = (int(v) for v in np.argwhere(meta["apron_mask"])[0])
    assert _mat(cells, chem, (apron_x, 2, apron_z)) == "soil"
    material = np.array(cells.material)
    material[apron_x, 3, apron_z] = chem.names.index("brick")
    placed = _support(_support(cells.replace(material=jnp.asarray(material, jnp.uint8)), chem), chem)
    assert _mat(placed, chem, (apron_x, 3, apron_z)) == "brick"
    assert len(_coords_of(placed, chem, "brick")) == len(bricks_before) + 1

    cells, _spawn, meta = build_building_cells(Config(16, 10, 16), chem, 42, side=0)
    bricks_before = _coords_of(cells, chem, "brick")
    assert bricks_before
    supported = _support(_support(cells, chem), chem)
    assert _coords_of(supported, chem, "brick") == bricks_before

    breach_x, breach_z = (int(v) for v in np.argwhere(meta["breach_mask"])[0])
    assert _mat(cells, chem, (breach_x, 2, breach_z)) == "rock"
    material = np.array(cells.material)
    material[breach_x, 3, breach_z] = chem.names.index("brick")
    placed = _support(_support(cells.replace(material=jnp.asarray(material, jnp.uint8)), chem), chem)
    assert _mat(placed, chem, (breach_x, 3, breach_z)) == "brick"
    assert len(_coords_of(placed, chem, "brick")) == len(bricks_before) + 1
