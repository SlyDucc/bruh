"""Tests for the support pass (ADR 0012, slice 9a): spans, breaks, and intact solids."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain, pc_off
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.passes.support import _support_pass_reference, support_pass
from evolutionary_neural_networks.matter.step import run_ticks
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.scenarios.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.sandbox_presets import matter_brain_config
from evolutionary_neural_networks.scenarios.scripted_tasks import batched_params

pytestmark = pytest.mark.xdist_group("passes")


@pytest.fixture(scope="module")
def support_jit(chem: Chemistry):
    """Return support_pass jitted once per shape for the non-canonical scenes below."""
    return jax.jit(lambda c, k, ph: support_pass(c, chem, k, ph))


def _cells(chem: Chemistry, placements: dict, size: tuple[int, int, int] = (12, 10, 12)) -> Cells:
    """Return initial cells on the given grid (default 12 by 10 by 12) with named materials placed."""
    cells = initial_cells(Config(*size), chem)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    return cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)


def _support(cells: Cells, run) -> Cells:
    """Run one support pass through the given jitted runner at key 0, phase 0."""
    return run(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))


def _mat(cells: Cells, chem: Chemistry, coord) -> str:
    """Return the material name at one cell."""
    return chem.names[int(cells.material[coord])]


def _pillar(x: int, z: int, name: str, top: int = 3) -> dict:
    """Return placements for a pillar standing on the bedrock floor."""
    return {(x, y, z): name for y in range(1, top + 1)}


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


def test_rock_plant_and_powder_never_break(chem: Chemistry, canonical_pass_jits) -> None:
    """Fall-default solids drop intact and never break; powder stays put.

    Floating rock and plant each drop 1 cell per run intact; the
    clay powder cell is ground and untouched (no move pass here).
    """
    placements = {(2, 5, 3): "rock", (5, 5, 2): "plant", (4, 6, 5): "clay"}
    run = canonical_pass_jits["support"]
    cells = _support(_cells(chem, placements, size=(8, 8, 8)), run)
    assert _mat(cells, chem, (2, 4, 3)) == "rock" and _mat(cells, chem, (2, 5, 3)) == "air"
    assert _mat(cells, chem, (5, 4, 2)) == "plant" and _mat(cells, chem, (5, 5, 2)) == "air"
    assert _mat(cells, chem, (4, 6, 5)) == "clay"
    cells = _support(cells, run)
    assert _mat(cells, chem, (2, 3, 3)) == "rock" and _mat(cells, chem, (5, 3, 2)) == "plant"
    assert _mat(cells, chem, (4, 6, 5)) == "clay"
    assert len(_coords_of(cells, chem, "rock")) == 1 and len(_coords_of(cells, chem, "plant")) == 1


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


def _centroid_y(cells: Cells, chem: Chemistry, name: str) -> float:
    """Return the mean y of cells holding material `name`."""
    ys = np.nonzero(np.asarray(cells.material) == chem.names.index(name))[1]
    return float(ys.mean())


def _coords_of(cells: Cells, chem: Chemistry, name: str) -> set:
    """Return the set of (x, y, z) coordinates holding material `name`."""
    coords = np.argwhere(np.asarray(cells.material) == chem.names.index(name))
    return {tuple(int(v) for v in coord) for coord in coords}


def test_wide_slab_falls_as_rigid_sequence(chem: Chemistry, canonical_pass_jits) -> None:
    """A floating rock slab wider than span falls intact, 1 cell per support tick.
    Contract (brief 243, mail 245): an unsupported fall-default solid
    (rock, span 2, no break_into) drops straight down as a connected
    shape on every run, keeps every cell, and stops on the floor
    shell. Descent is pinned per support_pass run, not per tick.
    """
    placements = {(x, y, 4): "rock" for x in range(2, 6) for y in (4, 5)}
    cells = _cells(chem, placements, size=(8, 8, 8))
    start = _coords_of(cells, chem, "rock")
    assert len(start) == 8
    # Three cells of air below the slab bottom (y=4) down to the floor shell (y=0).
    expected_centroids = [3.5, 2.5, 1.5, 1.5, 1.5]
    for tick, expected in enumerate(expected_centroids, start=1):
        cells = _support(cells, canonical_pass_jits["support"])
        assert _centroid_y(cells, chem, "rock") == expected, f"tick {tick}"
        rested = {(x, y - min(tick, 3), z) for (x, y, z) in start}
        assert _coords_of(cells, chem, "rock") == rested, f"tick {tick}: slab shape changed"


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


@pytest.mark.slow
def test_pc_off_rotation_does_not_block_fall(chem: Chemistry) -> None:
    """A PC-off body beside a falling slab never changes the descent.

    The body runs a `pc_off` GrowingBrain genome rotated through all four facings; `support_pass` never reads
    bodies, so the slab descends exactly 1 cell per tick for every facing. Pass rates disabled (slow, mail 344).
    Fast siblings: test_wide_slab_falls_as_rigid_sequence, test_step_world_lone_rock_lands_and_nudges.
    """
    placements = {(x, y, 5): "rock" for x in range(3, 9) for y in (6, 7)}
    cells = _cells(chem, placements)
    brain = GrowingBrain(matter_brain_config())
    carry = brain.initialize_carry(jax.random.PRNGKey(0), None)
    genomes = batched_params(pc_off(brain.init(jax.random.PRNGKey(1), carry, None)), 1)
    cfg = WorldConfig(grid=Config(12, 10, 12), max_agents=1, physics_ticks=1, use_pass_rates=False)
    step_jitted = jax.jit(lambda s, g: step_world(s, g, chem, brain, cfg))
    sequences = []
    for facing in range(4):
        state = init_world(cfg, chem, brain, jax.random.PRNGKey(0), spawn_pos=jnp.asarray([[2, 1, 5]]), cells=cells)
        state = state.replace(bodies=state.bodies.replace(facing=jnp.asarray([facing], jnp.int32)))
        centroids = []
        for _step in range(3):
            state, _metrics = step_jitted(state, genomes)
            centroids.append(_centroid_y(state.cells, chem, "rock"))
        sequences.append(centroids)
    assert sequences[0] == [5.5, 4.5, 3.5]
    assert all(sequence == sequences[0] for sequence in sequences[1:])


def test_lone_rock_falls_to_floor_preserving_payloads(chem: Chemistry, canonical_pass_jits) -> None:
    """A lone rock drops 1 cell per support run to the floor, payloads intact.
    The rock starts at `(3, 5, 3)` with temp 123, charge 7, age 11,
    burn 3. Each run drops it one cell, payloads travelling along;
    `light` stays put. At `(3, 1, 3)` on the floor shell it stays.
    """
    cells = _cells(chem, {(3, 5, 3): "rock"}, size=(8, 8, 8))
    temp = np.array(cells.temp)
    temp[3, 5, 3] = np.float32(123.0)
    charge = np.array(cells.charge)
    charge[3, 5, 3] = 7
    burn = np.array(cells.burn)
    burn[3, 5, 3] = 3
    age = np.array(cells.age)
    age[3, 5, 3] = 11
    light = np.array(cells.light)
    light[3, 5, 3] = np.float32(5.0)
    cells = cells.replace(
        temp=jnp.asarray(temp),
        charge=jnp.asarray(charge),
        burn=jnp.asarray(burn),
        age=jnp.asarray(age),
        light=jnp.asarray(light),
    )
    for expected_y in (4, 3, 2, 1, 1, 1):
        cells = _support(cells, canonical_pass_jits["support"])
        assert _coords_of(cells, chem, "rock") == {(3, expected_y, 3)}, expected_y
        assert float(cells.temp[3, expected_y, 3]) == 123.0
        assert int(cells.charge[3, expected_y, 3]) == 7
        assert int(cells.burn[3, expected_y, 3]) == 3
        assert int(cells.age[3, expected_y, 3]) == 11
    assert float(cells.light[3, 5, 3]) == 5.0 and float(cells.light[3, 1, 3]) == 0.0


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


def test_floating_2x2x2_rock_cube_falls_intact_without_shearing(chem: Chemistry, canonical_pass_jits) -> None:
    """A floating 2x2x2 rock cube drops intact, 1 cell per support run.

    The cube at `y=4, 5` visits `y=3, 4`, then `y=2, 3`, then
    `y=1, 2`, contiguous at every tick, then stops on the floor.
    """
    placements = {(x, y, z): "rock" for x in (3, 4) for y in (4, 5) for z in (3, 4)}
    cells = _cells(chem, placements, size=(8, 8, 8))
    start = _coords_of(cells, chem, "rock")
    assert len(start) == 8
    for tick in range(1, 6):
        cells = _support(cells, canonical_pass_jits["support"])
        drop = min(tick, 3)
        expected = {(x, y - drop, z) for (x, y, z) in start}
        assert _coords_of(cells, chem, "rock") == expected, f"tick {tick}"


def test_rock_on_sand_pile_sinks_when_sand_flows(chem: Chemistry, canonical_run_tick) -> None:
    """A rock on a sand pile follows the sand down as it slides away.

    Two sand cells sit on a rock ledge (`y=1, 2`, `x=2..5`) with
    rock on top at `(5, 5, 5)`. Powder grounds it until the move
    pass slides the sand off; then support drops it one cell after
    the sand. After 8 ticks (mail 369) it rests at `(5, 3, 5)`.
    """
    placements = {(x, y, 5): "rock" for x in range(2, 6) for y in (1, 2)}
    placements[(5, 3, 5)] = "sand"
    placements[(5, 4, 5)] = "sand"
    placements[(5, 5, 5)] = "rock"
    cells = _cells(chem, placements, size=(8, 8, 8))
    assert _mat(cells, chem, (5, 5, 5)) == "rock"
    rolled = cells
    for tick in range(8):  # canonical all-pass ticks; same keys as run_ticks (round 3 S1)
        rolled = canonical_run_tick(rolled, jax.random.PRNGKey(7), tick)
    assert _mat(rolled, chem, (5, 3, 5)) == "rock"
    assert _mat(rolled, chem, (5, 4, 5)) == "air" and _mat(rolled, chem, (5, 5, 5)) == "air"
    assert len(_coords_of(rolled, chem, "sand")) == 2
    assert all(_mat(rolled, chem, (x, 2, 5)) == "rock" for x in range(2, 6))


def test_rock_sinks_in_water_while_ice_floats(chem: Chemistry, canonical_pass_jits) -> None:
    """Rock (2700) sinks through water (1000); ice (917) floats on it.

    The rock displaces one water cell per support run until it rests on the floor shell; the ice falls through
    air and stops on top of its water column. Material counts stay exact throughout.
    """
    run = canonical_pass_jits["support"]
    placements = {(3, y, 3): "water" for y in range(1, 5)}
    placements[(3, 5, 3)] = "rock"
    cells = _cells(chem, placements, size=(8, 8, 8))
    for expected_y in (4, 3, 2, 1, 1):
        cells = _support(cells, run)
        assert _coords_of(cells, chem, "rock") == {(3, expected_y, 3)}, expected_y
        assert len(_coords_of(cells, chem, "water")) == 4
    assert _mat(cells, chem, (3, 5, 3)) == "water"

    placements = {(4, y, 4): "water" for y in range(1, 3)}
    placements[(4, 5, 4)] = "ice"
    cells = _cells(chem, placements, size=(8, 8, 8))
    for expected_y in (4, 3, 3, 3):
        cells = _support(cells, run)
        assert _coords_of(cells, chem, "ice") == {(4, expected_y, 4)}, expected_y
        assert len(_coords_of(cells, chem, "water")) == 2
    assert _mat(cells, chem, (4, 2, 4)) == "water" and _mat(cells, chem, (4, 4, 4)) == "air"


def test_support_fall_conserves_material_and_payload_multisets_and_matches_jit(
    chem: Chemistry, canonical_pass_jits
) -> None:
    """Random fall-default grids conserve every payload multiset; canonical equals reference.

    The interior holds random fall-default solids, fluids, and
    powders (no `break` materials; see the cantilever tests), each
    cell with random temp, charge, burn, age. Three runs must
    permute whole columns only, and canonical equals reference.
    """
    rng = np.random.default_rng(1234)
    cells = _cells(chem, {}, size=(8, 8, 8))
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
        parts = [np.asarray(c.material).ravel().tolist(), np.asarray(c.temp, dtype=np.float32).ravel().tolist()]
        parts += [np.asarray(getattr(c, f)).ravel().tolist() for f in ("charge", "burn", "age")]
        return sorted(zip(*parts, strict=True))

    before = multiset(cells)
    reference_jit = jax.jit(lambda c, k, ph: _support_pass_reference(c, chem, k, ph))
    eager = cells
    for _round in range(3):
        eager = reference_jit(eager, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    jitted = cells
    for _round in range(3):
        jitted = _support(jitted, canonical_pass_jits["support"])
    assert multiset(eager) == before
    assert not np.array_equal(np.asarray(eager.material), material), "random grid produced no fall"
    for field in ("material", "temp", "charge", "burn", "age", "light", "odor", "sound"):
        np.testing.assert_array_equal(np.asarray(getattr(jitted, field)), np.asarray(getattr(eager, field)))


def test_step_world_lone_rock_lands_and_nudges(chem: Chemistry, canonical_logit_brain, canonical_step_logit) -> None:
    """One canonical logit `step_world` on the 8-cube: physics drops the rock, then burial nudges the body up unharmed.

    Round 3 S1 (mail 383): zero logits are a noop, so positions stay deterministic
    (a GrowingBrain step could move them); second idle body pins the 2-agent shape.
    """
    genomes = jnp.zeros((2, 13), jnp.float32)
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1, use_pass_rates=True)
    cells = _cells(chem, {(2, 2, 2): "rock"}, size=(8, 8, 8))
    state = init_world(
        cfg,
        chem,
        canonical_logit_brain,
        jax.random.PRNGKey(0),
        spawn_pos=jnp.asarray([[2, 1, 2], [5, 1, 5]]),
        cells=cells,
    )
    health_before = float(np.asarray(state.bodies.health)[0])
    state, _metrics = canonical_step_logit(state, genomes)
    assert _coords_of(state.cells, chem, "rock") == {(2, 1, 2)}
    assert np.asarray(state.bodies.pos).tolist() == [[2, 2, 2], [5, 1, 5]]
    assert float(np.asarray(state.bodies.health)[0]) == health_before


def test_falling_rock_landing_on_body_nudges_or_crushes(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Via `step_world`: a lone landed rock nudges up; a cube crushes.

    Round 3 S1 (brief 372 section 3C): canonical logit step on the
    8-cube replaces the slow eager step. `step_world` runs
    `resolve_burial` after physics: the lone rock leaves air above,
    so the body nudges to `y=2` unharmed; the 2x2x2 cube fills that
    cell too, so the body stays trapped and takes crush_damage.
    Pass rates on: support rate 1 runs every tick, so solids drop one cell
    per step. The cube spans x,z in (4, 5) (mail 383), clear of the x=7/z=7
    shell: it lands on step 2 and crushes on steps 2 and 3.
    """
    from evolutionary_neural_networks.matter.bodies import BodyConfig

    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1, use_pass_rates=True)
    genomes = jnp.zeros((2, 13), jnp.float32)

    def run_three_steps(placements: dict):
        """Run one body under falling rock for three canonical world steps."""
        cells = _cells(chem, placements, size=(8, 8, 8))
        state = init_world(
            cfg,
            chem,
            canonical_logit_brain,
            jax.random.PRNGKey(0),
            spawn_pos=jnp.asarray([[5, 1, 5], [2, 1, 2]]),
            cells=cells,
        )
        health_before = float(np.asarray(state.bodies.health)[0])
        state, _metrics = canonical_step_logit(state, genomes)
        mid = (np.asarray(state.bodies.pos).tolist(), _coords_of(state.cells, chem, "rock"))
        state, _metrics = canonical_step_logit(state, genomes)
        state, _metrics = canonical_step_logit(state, genomes)
        return state, health_before, mid

    state, health_before, mid = run_three_steps({(5, 3, 5): "rock"})
    assert mid == ([[5, 1, 5], [2, 1, 2]], {(5, 2, 5)})
    assert _coords_of(state.cells, chem, "rock") == {(5, 1, 5)}
    assert np.asarray(state.bodies.pos).tolist() == [[5, 2, 5], [2, 1, 2]]
    assert float(np.asarray(state.bodies.health)[0]) == health_before

    cube = {(x, y, z): "rock" for x in (4, 5) for y in (3, 4) for z in (4, 5)}
    state, health_before, mid = run_three_steps(cube)
    assert mid[0] == [[5, 1, 5], [2, 1, 2]]
    expected_cube = {(x, y, z) for x in (4, 5) for y in (1, 2) for z in (4, 5)}
    assert _coords_of(state.cells, chem, "rock") == expected_cube
    assert np.asarray(state.bodies.pos).tolist() == [[5, 1, 5], [2, 1, 2]]
    assert float(np.asarray(state.bodies.health)[0]) == health_before - 2 * BodyConfig().crush_damage


def test_building_and_stepup_placed_bricks_stay_supported(chem: Chemistry, support_jit) -> None:
    """Scenario bricks stay brick under `support_pass` through repeated runs,
    including bricks on the step-up apron and in the building breach. Builder
    minimum grids (mail 369): step-up 12x10x12, building 14x8x14.
    """
    from evolutionary_neural_networks.scenarios.building import build_building_cells
    from evolutionary_neural_networks.scenarios.step_up import build_step_up_cells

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
