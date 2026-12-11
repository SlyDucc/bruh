"""Tests for cells, the move pass, and the step runner (ADR 0012, slice 2).

Exact cases run one move pass at phase 0 on an 8x8x8 grid. The
placements sit in block (1, 1, 1), covering coordinates 2 and 3 on
each axis, so the swapped pairs are interior cells. On a 4x4x4 grid
at phase 0 every interior cell instead pairs with a shell cell, so
no interior swap could run there. Keys are fixed; the sideways key
was picked by an offline probe for a draw below the water spread
chance. Random cases use a fixed numpy seed and few ticks.
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import (
    Cells,
    Config,
    block_offset,
    from_corners,
    initial_cells,
    to_corners,
)
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.move import move_pass
from evolutionary_neural_networks.matter.step import run_tick, run_ticks

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
KEY_VERTICAL = 0
KEY_SIDEWAYS = 2
KEY_SMOKE_SIDEWAYS = 2
KEY_STEAM_SIDEWAYS = 3


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _name_id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells_with(chem: Chemistry, size: int, placements: dict[tuple[int, int, int], str]) -> Cells:
    """Return initial cells of one cubic size with named materials placed."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = _name_id(chem, name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def _expected_material(chem: Chemistry, size: int, placements: dict[tuple[int, int, int], str]) -> np.ndarray:
    """Return the expected material array: shell, air interior, placements."""
    cells = _cells_with(chem, size, placements)
    return np.array(cells.material)


def _shell_mask(size: int) -> np.ndarray:
    """Return where a cubic grid of one size is on its outer shell."""
    index = np.arange(size)
    shell_x = (index == 0) | (index == size - 1)
    mask = np.zeros((size, size, size), dtype=bool)
    mask[shell_x, :, :] = True
    mask[:, shell_x, :] = True
    mask[:, :, shell_x] = True
    return mask


def _run_move(
    chem: Chemistry, size: int, placements: dict[tuple[int, int, int], str], seed: int
) -> tuple[Cells, Cells]:
    """Run one move pass at phase 0 with a fixed key seed."""
    cells = _cells_with(chem, size, placements)
    return cells, move_pass(cells, chem, jax.random.PRNGKey(seed), 0)


def test_config_rejects_odd_and_small_dims() -> None:
    """Config asserts every size is even and at least 4."""
    with pytest.raises(AssertionError):
        Config(5, 4, 4)
    with pytest.raises(AssertionError):
        Config(4, 3, 4)
    with pytest.raises(AssertionError):
        Config(4, 4, 7)
    with pytest.raises(AssertionError):
        Config(2, 4, 4)


def test_block_offset_bits() -> None:
    """Block offset bits map phase to x, y, and z offsets in order."""
    assert block_offset(0) == (0, 0, 0)
    assert block_offset(1) == (1, 0, 0)
    assert block_offset(2) == (0, 1, 0)
    assert block_offset(4) == (0, 0, 1)
    assert block_offset(7) == (1, 1, 1)
    assert block_offset(8) == (0, 0, 0)


def test_initial_cells_shell_shapes_and_dtypes(chem: Chemistry) -> None:
    """Initial cells have a bedrock shell, air interior, and exact fields."""
    cells = initial_cells(Config(4, 4, 4), chem)
    bedrock = _name_id(chem, "bedrock")
    air = _name_id(chem, "air")
    material = np.array(cells.material)
    shell = _shell_mask(4)
    assert cells.material.shape == (4, 4, 4)
    assert cells.material.dtype == jnp.uint8
    assert np.all(material[shell] == bedrock)
    assert np.all(material[~shell] == air)
    assert float(cells.temp[0, 0, 0]) == float(chem.start_temp[bedrock])
    assert float(cells.temp[1, 1, 1]) == float(chem.start_temp[air])
    assert cells.temp.shape == (4, 4, 4) and cells.temp.dtype == jnp.bfloat16
    assert cells.charge.shape == (4, 4, 4) and cells.charge.dtype == jnp.int8
    assert cells.burn.shape == (4, 4, 4) and cells.burn.dtype == jnp.uint8
    assert cells.age.shape == (4, 4, 4) and cells.age.dtype == jnp.uint8
    assert cells.light.shape == (4, 4, 4) and cells.light.dtype == jnp.bfloat16
    assert cells.odor.shape == (2, 2, 2) and cells.odor.dtype == jnp.bfloat16
    assert cells.sound.shape == (2, 2, 2) and cells.sound.dtype == jnp.bfloat16
    for field in (cells.charge, cells.burn, cells.age, cells.light, cells.odor, cells.sound):
        assert np.all(np.array(field) == 0)


@pytest.mark.slow
def test_sand_falls_over_air(chem: Chemistry) -> None:
    """Sand over air exchanges downward, and its temp moves with it."""
    cells = _cells_with(chem, 8, {(3, 3, 3): "sand"})
    temp = np.array(cells.temp)
    temp[3, 3, 3] = np.float32(99.0)
    cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    out = move_pass(cells, chem, jax.random.PRNGKey(KEY_VERTICAL), 0)
    assert out is not cells
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 2, 3): "sand"}))
    expected_temp = np.array(cells.temp)
    expected_temp[3, 3, 3] = np.array(cells.temp)[3, 2, 3]
    expected_temp[3, 2, 3] = np.float32(99.0)
    np.testing.assert_array_equal(np.array(out.temp), expected_temp)


@pytest.mark.slow
def test_water_falls_over_air(chem: Chemistry) -> None:
    """Water over air exchanges downward in one phase 0 move pass."""
    _, out = _run_move(chem, 8, {(3, 3, 3): "water"}, KEY_VERTICAL)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 2, 3): "water"}))


@pytest.mark.slow
def test_steam_rises_under_water(chem: Chemistry) -> None:
    """Steam under water exchanges upward because water is denser."""
    _, out = _run_move(chem, 8, {(3, 2, 3): "steam", (3, 3, 3): "water"}, KEY_VERTICAL)
    expected = _expected_material(chem, 8, {(3, 3, 3): "steam", (3, 2, 3): "water"})
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_rock_stays_over_air(chem: Chemistry) -> None:
    """A solid rock over air does not move."""
    _, out = _run_move(chem, 8, {(3, 3, 3): "rock"}, KEY_VERTICAL)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 3, 3): "rock"}))


def test_powder_diagonal_slide_when_supported(chem: Chemistry) -> None:
    """Supported sand slides diagonally down into the first open target."""
    _, out = _run_move(chem, 8, {(3, 3, 3): "sand", (3, 2, 3): "rock"}, KEY_VERTICAL)
    expected = _expected_material(chem, 8, {(2, 2, 3): "sand", (3, 2, 3): "rock"})
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_liquid_sideways_spread(chem: Chemistry) -> None:
    """Water beside air spreads sideways into its x partner with the fixed key."""
    _, out = _run_move(chem, 8, {(3, 2, 3): "water"}, KEY_SIDEWAYS)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(2, 2, 3): "water"}))


def _random_cells(chem: Chemistry) -> Cells:
    """Return an 8x8x8 grid with a seeded random interior and bedrock shell."""
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    names = ("air", "sand", "water", "steam", "rock", "oil", "soil")
    ids = np.array([_name_id(chem, name) for name in names], dtype=np.uint8)
    rng = np.random.default_rng(7)
    material[1:-1, 1:-1, 1:-1] = rng.choice(ids, size=(6, 6, 6))
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def test_conservation_over_eight_ticks(chem: Chemistry) -> None:
    """Eight move ticks through the step loop keep each material count exact.

    The move pass alone runs here, because the other default passes
    change materials by design (phase changes, reactions, fire).
    """
    cells = _random_cells(chem)
    before = np.bincount(np.array(cells.material).ravel(), minlength=len(chem.names))
    out = run_ticks(cells, chem, jax.random.PRNGKey(0), 0, 8, passes=(move_pass,))
    after = np.bincount(np.array(out.material).ravel(), minlength=len(chem.names))
    np.testing.assert_array_equal(after, before)


@pytest.mark.slow
def test_determinism_and_shell_intact(chem: Chemistry) -> None:
    """The same key gives the same materials bit for bit, and the shell holds."""
    cells = _random_cells(chem)
    key = jax.random.PRNGKey(0)
    first = run_ticks(cells, chem, key, 0, 8)
    second = run_ticks(cells, chem, key, 0, 8)
    np.testing.assert_array_equal(np.array(first.material), np.array(second.material))
    shell = _shell_mask(8)
    bedrock = _name_id(chem, "bedrock")
    assert np.all(np.array(first.material)[shell] == bedrock)


def _cells_with_fields(
    chem: Chemistry,
    size: int,
    placements: dict[tuple[int, int, int], str],
    temps: dict[tuple[int, int, int], float] | None = None,
    burns: dict[tuple[int, int, int], int] | None = None,
) -> Cells:
    """Return cells with named materials plus exact temp and burn placements."""
    cells = _cells_with(chem, size, placements)
    if temps:
        temp = np.array(cells.temp)
        for coord, value in temps.items():
            temp[coord] = np.float32(value)
        cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    if burns:
        burn = np.array(cells.burn)
        for coord, value in burns.items():
            burn[coord] = value
        cells = cells.replace(burn=jnp.asarray(burn, dtype=jnp.uint8))
    return cells


def test_hot_water_falls_keeps_temp(chem: Chemistry) -> None:
    """Hot water over air falls and keeps temp 90 at its new cell."""
    cells = _cells_with_fields(chem, 8, {(3, 3, 3): "water"}, temps={(3, 3, 3): 90.0})
    out = move_pass(cells, chem, jax.random.PRNGKey(KEY_VERTICAL), 0)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 2, 3): "water"}))
    assert float(out.temp[3, 2, 3]) == 90.0
    assert float(out.temp[3, 3, 3]) == float(cells.temp[3, 2, 3])


def test_burning_cell_falls_keeps_burn(chem: Chemistry) -> None:
    """A burning water cell that falls keeps burn 5 at its new cell."""
    cells = _cells_with_fields(chem, 8, {(3, 3, 3): "water"}, burns={(3, 3, 3): 5})
    out = move_pass(cells, chem, jax.random.PRNGKey(KEY_VERTICAL), 0)
    assert int(out.burn[3, 2, 3]) == 5
    assert int(out.burn[3, 3, 3]) == 0


def test_steam_rises_under_air(chem: Chemistry) -> None:
    """Steam under air rises into the air cell above it (density 0.6 vs 1.2)."""
    _, out = _run_move(chem, 8, {(3, 2, 3): "steam"}, KEY_VERTICAL)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 3, 3): "steam"}))


def test_smoke_rises_under_air(chem: Chemistry) -> None:
    """Smoke under air rises into the air cell above it (density 1.0 vs 1.2)."""
    _, out = _run_move(chem, 8, {(3, 2, 3): "smoke"}, KEY_VERTICAL)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 3, 3): "smoke"}))


def test_hot_air_rises_over_cold_air(chem: Chemistry) -> None:
    """Hot air under cold air swaps up: temp 200 ends above temp 0."""
    cells = _cells_with_fields(chem, 8, {(3, 2, 3): "air", (3, 3, 3): "air"}, temps={(3, 2, 3): 200.0, (3, 3, 3): 0.0})
    out = move_pass(cells, chem, jax.random.PRNGKey(KEY_VERTICAL), 0)
    assert float(out.temp[3, 3, 3]) == 200.0
    assert float(out.temp[3, 2, 3]) == 0.0


def test_gas_sideways_spread_in_air(chem: Chemistry) -> None:
    """Smoke and steam beside air exchange sideways with a probed key."""
    _, out = _run_move(chem, 8, {(3, 3, 3): "smoke"}, KEY_SMOKE_SIDEWAYS)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(2, 3, 3): "smoke"}))
    _, out = _run_move(chem, 8, {(3, 3, 3): "steam"}, KEY_STEAM_SIDEWAYS)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(2, 3, 3): "steam"}))


def _random_field_cells(chem: Chemistry) -> Cells:
    """Return the seeded random grid with random temp, charge, burn, and age."""
    cells = _random_cells(chem)
    rng = np.random.default_rng(11)
    shape = (8, 8, 8)
    return cells.replace(
        temp=jnp.asarray(rng.integers(-50, 300, size=shape), dtype=jnp.bfloat16),
        charge=jnp.asarray(rng.integers(-3, 4, size=shape), dtype=jnp.int8),
        burn=jnp.asarray(rng.integers(0, 6, size=shape), dtype=jnp.uint8),
        age=jnp.asarray(rng.integers(0, 10, size=shape), dtype=jnp.uint8),
    )


def test_temp_multiset_conserved_under_move(chem: Chemistry) -> None:
    """One move pass keeps the sorted temp array exact on a random grid."""
    cells = _random_field_cells(chem)
    out = move_pass(cells, chem, jax.random.PRNGKey(0), 0)
    before = np.sort(np.array(cells.temp, dtype=np.float32).ravel())
    after = np.sort(np.array(out.temp, dtype=np.float32).ravel())
    np.testing.assert_array_equal(after, before)
    for field in ("charge", "burn", "age"):
        before_f = np.sort(np.array(getattr(cells, field)).ravel())
        after_f = np.sort(np.array(getattr(out, field)).ravel())
        np.testing.assert_array_equal(after_f, before_f)


@pytest.mark.slow
def test_jit_matches_eager(chem: Chemistry) -> None:
    """Jit of run_tick and run_ticks matches the eager result bit for bit."""
    cells = _random_field_cells(chem)
    key = jax.random.PRNGKey(0)
    eager_ticks = run_ticks(cells, chem, key, 0, 8)
    jit_ticks = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 8))(cells, key)
    eager_one = run_tick(cells, chem, key, 3)
    jit_one = jax.jit(lambda c, k: run_tick(c, chem, k, jnp.asarray(3, jnp.int32)))(cells, key)
    for eager, jitted in ((eager_ticks, jit_ticks), (eager_one, jit_one)):
        for field in ("material", "temp", "charge", "burn", "age"):
            np.testing.assert_array_equal(np.array(getattr(jitted, field)), np.array(getattr(eager, field)))


@pytest.mark.slow
def test_rates_skip_off_ticks(chem: Chemistry) -> None:
    """A pass rate above 1 runs the pass only on ticks that are multiples.

    With no rates, every pass runs on every tick. With rate 2,
    tick 1 returns the cells unchanged and tick 0 matches the
    no-rates result.
    """
    cells = _random_field_cells(chem)
    key = jax.random.PRNGKey(0)
    skipped = run_tick(cells, chem, key, 1, passes=(move_pass,), rates=(2,))
    for field in ("material", "temp", "charge", "burn", "age"):
        np.testing.assert_array_equal(np.array(getattr(skipped, field)), np.array(getattr(cells, field)))
    ran = run_tick(cells, chem, key, 0, passes=(move_pass,), rates=(2,))
    plain = run_tick(cells, chem, key, 0, passes=(move_pass,))
    for field in ("material", "temp", "charge", "burn", "age"):
        np.testing.assert_array_equal(np.array(getattr(ran, field)), np.array(getattr(plain, field)))


@pytest.mark.slow
def test_move_fori_compile_time(chem: Chemistry) -> None:
    """A fori_loop over move_pass lowers fast and does not grow with ticks.

    Timing splits trace plus HLO lowering from the XLA backend
    compile. Lowering the 2 tick graph must stay under 3 seconds,
    and the full compile of the 16 tick graph must stay within
    1.5 times the full compile of the 2 tick graph.
    """
    cells = initial_cells(Config(8, 8, 8), chem)
    key = jax.random.PRNGKey(0)

    def make_loop(n_ticks: int):
        """Return a jitted fori_loop over move_pass for one tick count."""

        def loop_fn(cells_in, key_in):
            def body(index, carry):
                return move_pass(carry, chem, key_in, index % 8)

            return jax.lax.fori_loop(jnp.asarray(0, jnp.int32), jnp.asarray(n_ticks, jnp.int32), body, cells_in)

        return loop_fn

    def timings(n_ticks: int) -> tuple[float, float]:
        """Return lowering seconds and total compile seconds for one tick count."""
        started = time.perf_counter()
        lowered = jax.jit(make_loop(n_ticks)).lower(cells, key)
        lowered_at = time.perf_counter()
        lowered.compile()
        return lowered_at - started, time.perf_counter() - started

    lower_two, total_two = timings(2)
    _, total_sixteen = timings(16)
    assert lower_two < 3.0
    assert total_sixteen <= 1.5 * total_two


def _distinct_field_cells(chem: Chemistry) -> Cells:
    """Return a 4x4x4 grid with random materials and distinct field values.

    Every cell holds a different temp, charge, burn, and age value,
    so each field multiset identifies its cells exactly.
    """
    cells = initial_cells(Config(4, 4, 4), chem)
    rng = np.random.default_rng(3)
    names = ("air", "sand", "water", "steam", "rock", "oil", "soil")
    ids = np.array([_name_id(chem, name) for name in names], dtype=np.uint8)
    material = rng.choice(ids, size=(4, 4, 4)).astype(np.uint8)
    index = np.arange(64, dtype=np.int32).reshape(4, 4, 4)
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(index, dtype=jnp.bfloat16),
        charge=jnp.asarray(index - 32, dtype=jnp.int8),
        burn=jnp.asarray(index, dtype=jnp.uint8),
        age=jnp.asarray(index, dtype=jnp.uint8),
    )


@pytest.mark.slow
def test_deferred_perm_conserves_distinct_fields(chem: Chemistry) -> None:
    """Distinct temp, charge, burn, and age multisets survive 8 ticks.

    The corner helpers round-trip at traced block offsets first.
    Eight ticks through the step loop then keep every field
    multiset exact, and jit matches the eager result bit for bit.
    """
    probe = jnp.asarray(np.arange(512, dtype=np.int32).reshape(8, 8, 8))
    for phase in (0, 7):
        offset = block_offset(jnp.asarray(phase, jnp.int32))
        np.testing.assert_array_equal(np.array(from_corners(to_corners(probe, offset), offset)), np.array(probe))
    cells = _distinct_field_cells(chem)
    key = jax.random.PRNGKey(5)
    eager = run_ticks(cells, chem, key, 0, 8, passes=(move_pass,))
    jitted = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 8, passes=(move_pass,)))(cells, key)
    assert np.any(np.array(eager.material) != np.array(cells.material))
    for field in ("material", "temp", "charge", "burn", "age"):
        before = np.sort(np.array(getattr(cells, field), dtype=np.float32).ravel())
        after = np.sort(np.array(getattr(eager, field), dtype=np.float32).ravel())
        np.testing.assert_array_equal(after, before)
        np.testing.assert_array_equal(np.array(getattr(jitted, field)), np.array(getattr(eager, field)))


def test_move_pass_matches_perf3_golden(chem: Chemistry) -> None:
    """Packed-payload move matches the git-pinned pre-perf-3 snapshot exactly."""
    rng = np.random.default_rng(42)
    cells = initial_cells(Config(8, 8, 8), chem)
    pick = [
        chem.names.index(n) for n in ("soil", "clay", "sand", "wood", "water", "air", "brick", "seed", "glass", "rock")
    ]
    material = np.array(cells.material)
    material[1:-1, 1:3, 1:-1] = rng.choice(pick, size=material[1:-1, 1:3, 1:-1].shape).astype(np.uint8)
    material[2:6, 3:5, 2:6] = rng.choice(pick, size=(4, 2, 4)).astype(np.uint8)
    material[3, 5, 3] = chem.names.index("fire")
    cells = cells.replace(
        material=jnp.asarray(material, jnp.uint8),
        temp=jnp.asarray(rng.normal(20.0, 30.0, (8, 8, 8)), jnp.bfloat16),
        charge=jnp.asarray(rng.integers(-5, 5, (8, 8, 8)), jnp.int8),
        burn=jnp.asarray(rng.integers(0, 4, (8, 8, 8)), jnp.uint8),
        age=jnp.asarray(rng.integers(0, 9, (8, 8, 8)), jnp.uint8),
    )
    golden = np.load(Path(__file__).parent / "golden_perf3_move.npz")
    run = jax.jit(lambda c, k, ph: move_pass(c, chem, k, ph))
    keys = jax.random.split(jax.random.PRNGKey(123), 16)
    for t in range(16):
        cells = run(cells, keys[t], t)
        jax.block_until_ready(cells.material)
        for field in ("material", "temp", "charge", "burn", "age"):
            want = golden[field][t]
            got = np.asarray(getattr(cells, field))
            if want.dtype.kind == "V":
                got, want = got.view(np.uint16), want.view(np.uint16)
            np.testing.assert_array_equal(got, want)


def _shell_less(chem: Chemistry, placements: dict[tuple[int, int, int], str]) -> Cells:
    """Return shell-less 8x8x8 cells: air everywhere plus the placements."""
    cells = _cells_with(chem, 8, placements)
    material = np.full((8, 8, 8), _name_id(chem, "air"), dtype=np.uint8)
    for coord, name in placements.items():
        material[coord] = _name_id(chem, name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def test_move_no_toroidal_wrap_without_shell(chem: Chemistry) -> None:
    """No move crosses a wrap edge (0 <-> 7) on a shell-less grid.

    Across all phases 0..7: sand at y=0 stays at y=0 (never wraps
    to y=7), steam at y=7 and water at y=0 never swap across the
    y wrap, and water at x=7 (steam at z=7) never reaches the
    x=0 (z=0) face.
    """
    sand_id = _name_id(chem, "sand")
    air_id = _name_id(chem, "air")
    steam_id = _name_id(chem, "steam")
    water_id = _name_id(chem, "water")

    cells = _shell_less(chem, {(3, 0, 3): "sand"})
    for phase in range(8):
        for seed in range(3):
            out = move_pass(cells, chem, jax.random.PRNGKey(seed), phase)
            assert int(out.material[3, 0, 3]) == sand_id, (phase, seed)
            assert int(out.material[3, 7, 3]) == air_id, (phase, seed)

    placements = {(3, 7, 3): "steam", (3, 0, 3): "water"}
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if dx or dz:
                placements[(3 + dx, 7, 3 + dz)] = "rock"
                placements[(3 + dx, 0, 3 + dz)] = "rock"
    cells = _shell_less(chem, placements)
    for phase in range(8):
        for seed in range(3):
            out = move_pass(cells, chem, jax.random.PRNGKey(seed), phase)
            assert int(out.material[3, 7, 3]) == steam_id, (phase, seed)
            assert int(out.material[3, 0, 3]) == water_id, (phase, seed)

    run = jax.jit(lambda c, k, p: move_pass(c, chem, k, p))

    cells = _shell_less(chem, {(7, 3, 3): "water"})
    wraps = 0
    for phase in range(8):
        for seed in range(50):
            out = run(cells, jax.random.PRNGKey(seed), jnp.asarray(phase, jnp.int32))
            wraps += int(np.any(np.array(out.material)[0] == water_id))
    assert wraps == 0

    cells = _shell_less(chem, {(3, 3, 7): "water"})
    wraps = 0
    for phase in range(8):
        for seed in range(50):
            out = run(cells, jax.random.PRNGKey(seed), jnp.asarray(phase, jnp.int32))
            wraps += int(np.any(np.array(out.material)[:, :, 0] == water_id))
    assert wraps == 0

    cells = _shell_less(chem, {(3, 3, 7): "steam"})
    wraps = 0
    for phase in range(8):
        for seed in range(50):
            out = run(cells, jax.random.PRNGKey(seed), jnp.asarray(phase, jnp.int32))
            wraps += int(np.any(np.array(out.material)[:, :, 0] == steam_id))
    assert wraps == 0
