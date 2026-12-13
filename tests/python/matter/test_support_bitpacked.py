"""Contract tests for the bit-packed support pass (brief 276, section 1.2).

The current int16 plus associative-scan implementation must be
preserved as `_support_pass_reference` in the support module. The
bit-packed `support_pass` (for grids with `size_y <= 32`) must match
that reference bit for bit on every `Cells` field, must ground the
top row only through real support (side walls and powder included),
must handle bit 31 at `Y = 32` without overflow, must fall back to
the reference at `Y = 34`, and must trace without any scan or while
primitive at `Y <= 32`.

Execution tests run through module-scoped jits, one compile per
grid shape (round 3 S1): Y spans 8..34, so no single canonical shape
fits. The slow tests keep explicit `disable_jit` parity guards
(brief 372 section 3B). The jaxpr test uses `jax.make_jaxpr` only.
Default tier keeps the 20-grid random subset (mail 369) and the
Y=34 fallback check (mail 372); the full sweep and edges are slow.
"""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.passes.support import _support_pass_reference, support_pass

pytestmark = pytest.mark.xdist_group("passes")

FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")


@pytest.fixture(scope="module")
def support_runners(chem: Chemistry):
    """Return (new, reference) support passes jitted once per grid shape."""
    new = jax.jit(lambda c, k, ph: support_pass(c, chem, k, ph))
    ref = jax.jit(lambda c, k, ph: _support_pass_reference(c, chem, k, ph))
    return new, ref


def _reference():
    """Return the preserved reference support pass from the support module."""
    from evolutionary_neural_networks.matter.passes.support import _support_pass_reference

    return _support_pass_reference


def _raw(arr) -> np.ndarray:
    """Return raw integer bits for one leaf, so bf16 and float32 compare exactly."""
    leaf = jnp.asarray(arr)
    if leaf.dtype == jnp.bfloat16:
        return np.asarray(leaf.view(jnp.uint16))
    if leaf.dtype == jnp.float32:
        return np.asarray(leaf.view(jnp.uint32))
    return np.asarray(leaf)


def _assert_cells_bit_exact(first: Cells, second: Cells, label: str) -> None:
    """Assert two cells match bit for bit on all eight fields."""
    for field in FIELDS:
        first_raw = _raw(getattr(first, field))
        second_raw = _raw(getattr(second, field))
        assert first_raw.shape == second_raw.shape, f"{label}: {field} shape {first_raw.shape} != {second_raw.shape}"
        np.testing.assert_array_equal(first_raw, second_raw, err_msg=f"{label}: field {field}")


_BASE_CELLS: dict = {}
_START_TEMP: dict = {}


def _base_cells(chem: Chemistry, shape: tuple[int, int, int]) -> Cells:
    """Return the cached bare grid of one shape (round-4 E).

    `initial_cells` runs eager jnp ops per call, one kernel per op and
    shape; the random sweep builds 20 grids (mail 386 item 6 row:
    3.1 s, 79 compiles). Callers copy fields into numpy first, so the
    cached leaves are never mutated.
    """
    key = (id(chem), shape)
    cells = _BASE_CELLS.get(key)
    if cells is None:
        cells = initial_cells(Config(*shape), chem)
        _BASE_CELLS[key] = cells
    return cells


def _start_temp_np(chem: Chemistry) -> np.ndarray:
    """Return catalog start temperatures as one cached numpy array."""
    start = _START_TEMP.get(id(chem))
    if start is None:
        start = np.asarray(chem.start_temp)
        _START_TEMP[id(chem)] = start
    return start


def _random_cells(chem: Chemistry, shape: tuple[int, int, int], rng: np.random.Generator) -> Cells:
    """Return a grid filled with every catalog material and random payloads.

    Every field is built and cast in numpy (bf16 via `ml_dtypes`), then
    transferred with one `jnp.asarray` each, so setup compiles no cast
    or indexing kernels per grid (round-4 E, mail 386 item 6).
    """
    cells = _base_cells(chem, shape)
    count = len(chem.names)
    material = rng.integers(0, count, size=shape).astype(np.uint8)
    # Plant every material id at least once in the interior, so every
    # catalog span (0, 1, 2, 3, 100) occurs in every random grid.
    interior_coords = [
        (x, y, z) for x in range(1, shape[0] - 1) for y in range(1, shape[1] - 1) for z in range(1, shape[2] - 1)
    ]
    picks = rng.permutation(len(interior_coords))[:count]
    for material_id, pick in enumerate(picks):
        material[interior_coords[int(pick)]] = material_id
    half = (shape[0] // 2, shape[1] // 2, shape[2] // 2)
    temp = rng.choice(np.array([0.0, 20.0, 50.0, 100.0], dtype=np.float32), size=shape)
    return cells.replace(
        material=jnp.asarray(material),
        temp=jnp.asarray(temp.astype(ml_dtypes.bfloat16)),
        charge=jnp.asarray(rng.integers(-5, 6, size=shape).astype(np.int8)),
        burn=jnp.asarray(rng.integers(0, 4, size=shape).astype(np.uint8)),
        age=jnp.asarray(rng.integers(0, 10, size=shape).astype(np.uint8)),
        light=jnp.asarray((rng.random(shape, dtype=np.float32) * 10.0).astype(ml_dtypes.bfloat16)),
        odor=jnp.asarray((rng.random(half, dtype=np.float32) * 10.0).astype(ml_dtypes.bfloat16)),
        sound=jnp.asarray((rng.random(half, dtype=np.float32) * 10.0).astype(ml_dtypes.bfloat16)),
    )


def _cells_with(chem: Chemistry, shape: tuple[int, int, int], placements: dict) -> Cells:
    """Return initial cells of `shape` with named materials placed at coordinates."""
    cells = _base_cells(chem, shape)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    temp = _start_temp_np(chem)[material].astype(ml_dtypes.bfloat16)
    return cells.replace(material=jnp.asarray(material), temp=jnp.asarray(temp))


def _mat(cells: Cells, chem: Chemistry, coord) -> str:
    """Return the material name at one cell."""
    return chem.names[int(cells.material[coord])]


def _run_both(chem: Chemistry, cells: Cells, passes: int, label: str, runners=None) -> Cells:
    """Run `passes` new and reference passes, asserting equality after each.

    With `runners` the passes are the jitted pair; without, the slow
    parity guards call the passes directly.
    """
    if runners is None:

        def new_run(c, k, ph):
            """Run the new support pass directly (slow parity guard)."""
            return support_pass(c, chem, k, ph)

        def ref_run(c, k, ph):
            """Run the reference support pass directly (slow parity guard)."""
            return _reference()(c, chem, k, ph)
    else:
        new_run, ref_run = runners
    key = jax.random.PRNGKey(0)
    phase = jnp.asarray(0, jnp.int32)
    new_cells, ref_cells = cells, cells
    for step in range(passes):
        new_cells = new_run(new_cells, key, phase)
        ref_cells = ref_run(ref_cells, key, phase)
        _assert_cells_bit_exact(new_cells, ref_cells, f"{label} pass {step + 1}")
    return new_cells


# Default subset (mail 369): 20 of the 40 grids, every Y and span kept (full row: 20.3 s, 558 compiles).
_DEFAULT_SEEDS = {8: (0, 1, 2), 16: (0, 1, 2, 3, 4), 24: (0, 1, 2, 3, 4), 32: (0, 1, 2, 3, 4, 5, 6)}


def _check_random_grids(chem: Chemistry, seeds_by_y: dict, runners=None) -> None:
    """Check seeded random grids at each Y in `seeds_by_y` against the reference for 3 passes each.

    Round-4 E keeps the seeded 20-grid default (mail 369) and the
    per-height jitted runners (one compile per runner per Y shape);
    the other 79-compile storm came from eager setup in
    `_random_cells`, now numpy-built (round3-over1s row 3.1 s / 79).
    """
    reference = _reference()
    new_run = runners[0] if runners is not None else None
    ref_run = runners[1] if runners is not None else None
    assert {0, 1, 2, 3, 100} <= {int(v) for v in np.asarray(chem.span)}, "catalog spans changed; update this test"
    key = jax.random.PRNGKey(0)
    phase = jnp.asarray(0, jnp.int32)
    for size_y, seeds in seeds_by_y.items():
        shape = (8, size_y, 8)
        for seed in seeds:
            rng = np.random.default_rng(1000 * size_y + seed)
            new_cells = _random_cells(chem, shape, rng)
            ref_cells = new_cells
            # Every catalog material occurs at least once in the starting grid.
            assert {int(v) for v in np.asarray(new_cells.material).ravel()} == set(range(len(chem.names)))
            for step in range(3):
                if new_run is not None:
                    new_cells = new_run(new_cells, key, phase)
                    ref_cells = ref_run(ref_cells, key, phase)
                else:
                    new_cells = support_pass(new_cells, chem, key, 0)
                    ref_cells = reference(ref_cells, chem, key, 0)
                _assert_cells_bit_exact(new_cells, ref_cells, f"Y={size_y} seed={seed} pass={step + 1}")


def test_bitpacked_matches_reference_random_grids_all_spans(chem: Chemistry, support_runners) -> None:
    """Random all-material grids (20-grid seeded subset of the 40; slow sibling runs all) for 3 passes."""
    _check_random_grids(chem, _DEFAULT_SEEDS, support_runners)


@pytest.mark.slow
def test_bitpacked_matches_reference_random_grids_full_sweep_slow(chem: Chemistry) -> None:
    """Full 40-grid sweep, Y in (8, 16, 24, 32), seeds 0..9, 3 passes each. Fast sibling: the subset test.

    Explicit `disable_jit`: slow parity guard (brief 372 section 3B rule 4b).
    """
    with jax.disable_jit():
        _check_random_grids(chem, {size_y: tuple(range(10)) for size_y in (8, 16, 24, 32)})


@pytest.mark.slow
def test_bitpacked_edge_cases_sky_ungrounded_y32(chem: Chemistry) -> None:
    """Top row, side walls, powder, bit 31 at Y=32. Slow: 12.5 s / 469 compiles cold.

    Scenarios are pinned to Y=16/32 coordinates, so grids cannot shrink without changing the
    asserted placements. Fast siblings: the 20-grid random test, the jaxpr test, and the
    default Y=34 fallback test in this file.
    Explicit `disable_jit`: slow parity guard (brief 372 section 3B rule 4b).
    """
    with jax.disable_jit():
        _check_edge_cases(chem)


def test_bitpacked_y34_fallback_matches_reference(chem: Chemistry, support_runners) -> None:
    """Y=34 exceeds the bit-packed width: `support_pass` falls back to the reference and matches it.

    Default sibling of the slow edge-case test (mail 372); random grids stop at Y=32.
    """
    rng = np.random.default_rng(7)
    cells = _random_cells(chem, (8, 34, 8), rng)
    _run_both(chem, cells, 2, "Y=34 fallback", support_runners)


def _check_edge_cases(chem: Chemistry) -> None:
    """Run the top-row, side-wall, powder, and bit-31 scenarios against the reference."""
    _reference()

    # Top row: the reference exempts every border cell (its unsupported
    # check runs on the [1:-1, 1:-1, 1:-1] interior only), so top-row
    # cells never break whatever their support. Bit-exactness with the
    # reference is the contract here (276 invariant 1); the bitpacked
    # shell mask must likewise keep border columns grounded.
    cells = _run_both(chem, _cells_with(chem, (10, 16, 10), {(5, 15, 5): "glass"}), 1, "top glass")
    assert _mat(cells, chem, (5, 15, 5)) == "glass"
    placements = {(3, y, 4): "wood" for y in range(1, 16)}
    for x in (4, 5, 6, 7):
        placements[(x, 15, 4)] = "wood"
    cells = _run_both(chem, _cells_with(chem, (10, 16, 10), placements), 1, "top cantilever")
    for x in (4, 5, 6, 7):
        assert _mat(cells, chem, (x, 15, 4)) == "wood", x

    # Side walls are grounded at every height: glass one cell in from a
    # grounded wood wall column holds its span-1 support at the top row,
    # on both the x=0 and z=0 walls. Distant top-row glass also holds,
    # per the border exemption above.
    placements = {(0, y, 5): "wood" for y in range(16)}
    placements.update({(5, y, 0): "wood" for y in range(16)})
    placements[(1, 15, 5)] = "glass"
    placements[(5, 15, 1)] = "glass"
    placements[(3, 15, 5)] = "glass"
    cells = _run_both(chem, _cells_with(chem, (10, 16, 10), placements), 1, "side walls")
    assert _mat(cells, chem, (1, 15, 5)) == "glass"
    assert _mat(cells, chem, (5, 15, 1)) == "glass"
    assert _mat(cells, chem, (3, 15, 5)) == "glass"

    # Powder grounds only the solid directly above it: glass above clay
    # holds, while glass beside the powder, hanging below it, or above a
    # one-cell air gap breaks to sand.
    placements = {(5, 3, 5): "clay", (5, 2, 5): "glass", (5, 4, 5): "glass", (5, 6, 5): "glass", (6, 3, 5): "glass"}
    cells = _run_both(chem, _cells_with(chem, (10, 16, 10), placements), 1, "powder grounding")
    assert _mat(cells, chem, (5, 4, 5)) == "glass"
    assert _mat(cells, chem, (5, 2, 5)) == "sand"
    assert _mat(cells, chem, (5, 6, 5)) == "sand"
    assert _mat(cells, chem, (6, 3, 5)) == "sand"

    # Y=32 uses bit 31: a wood pillar to the top row carries the
    # cantilever at y=31, and top glass holds by the border exemption
    # (no shift overflow grounds it spuriously either — the _run_both
    # bit-exact asserts above pin this against the reference).
    placements = {(3, y, 4): "wood" for y in range(1, 32)}
    for x in (4, 5, 6, 7):
        placements[(x, 31, 4)] = "wood"
    placements[(8, 31, 8)] = "glass"
    cells = _run_both(chem, _cells_with(chem, (10, 32, 10), placements), 1, "Y=32 bit 31")
    for x in (4, 5, 6, 7):
        assert _mat(cells, chem, (x, 31, 4)) == "wood", x
    assert _mat(cells, chem, (8, 31, 8)) == "glass"


def _count_primitives(jaxpr, counts: dict) -> dict:
    """Count every primitive in a jaxpr, recursing into nested sub-jaxprs."""
    for eqn in jaxpr.eqns:
        counts[eqn.primitive.name] = counts.get(eqn.primitive.name, 0) + 1
        stack = list(eqn.params.values())
        while stack:
            value = stack.pop()
            if hasattr(value, "eqns"):
                _count_primitives(value, counts)
            elif isinstance(value, dict):
                stack.extend(value.values())
            elif isinstance(value, (list, tuple)):
                stack.extend(value)
    return counts


def test_bitpacked_support_has_zero_associative_scan_in_jaxpr(chem: Chemistry) -> None:
    """The bit-packed support pass traces with zero scan and while primitives at Y <= 32."""
    for size_y in (16, 32):
        cells = initial_cells(Config(12, size_y, 12), chem)
        traced = jax.make_jaxpr(lambda c: support_pass(c, chem, jax.random.PRNGKey(0), 0))(cells)
        counts = _count_primitives(traced.jaxpr, {})
        assert counts.get("scan", 0) == 0, f"Y={size_y}: {counts.get('scan', 0)} scan primitives in support_pass jaxpr"
        assert counts.get("while", 0) == 0, (
            f"Y={size_y}: {counts.get('while', 0)} while primitives in support_pass jaxpr"
        )
