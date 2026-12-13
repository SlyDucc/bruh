"""Tests for move-pass field conservation, golden parity, and wrap edges."""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import (
    KEY_SMOKE_SIDEWAYS,
    KEY_STEAM_SIDEWAYS,
    KEY_VERTICAL,
    _cells_with_fields,
    _distinct_field_cells,
    _expected_material,
    _name_id,
    _random_field_cells,
    _run_move,
)

from evolutionary_neural_networks.matter.cells import (
    Config,
    block_offset,
    from_corners,
    initial_cells,
    to_corners,
)
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.move import move_pass
from evolutionary_neural_networks.matter.step import run_tick, run_ticks

pytestmark = pytest.mark.uncompiled

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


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


@pytest.mark.slow
def test_deferred_perm_conserves_distinct_fields(chem: Chemistry) -> None:
    """Distinct temp, charge, burn, and age multisets survive 8 ticks.

    The corner helpers round-trip at traced block offsets first.
    Eight ticks through the step loop then keep every field
    multiset exact. Eager only (mail 353): the old jit half ran
    under disable_jit, so it compared eager with eager.
    """
    probe = jnp.asarray(np.arange(512, dtype=np.int32).reshape(8, 8, 8))
    for phase in (0, 7):
        offset = block_offset(jnp.asarray(phase, jnp.int32))
        np.testing.assert_array_equal(np.array(from_corners(to_corners(probe, offset), offset)), np.array(probe))
    cells = _distinct_field_cells(chem)
    key = jax.random.PRNGKey(5)
    eager = run_ticks(cells, chem, key, 0, 8, passes=(move_pass,))
    assert np.any(np.array(eager.material) != np.array(cells.material))
    for field in ("material", "temp", "charge", "burn", "age"):
        before = np.sort(np.array(getattr(cells, field), dtype=np.float32).ravel())
        after = np.sort(np.array(getattr(eager, field), dtype=np.float32).ravel())
        np.testing.assert_array_equal(after, before)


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
    # Eager only (mail 353): under disable_jit the old jit wrapper was eager anyway.
    run = lambda c, k, ph: move_pass(c, chem, k, ph)  # noqa: E731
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


def _toroidal_placements4() -> dict[tuple[int, int, int], str]:
    """Return steam-over-water placements ringed by rock on both wrap rows of a 4-cube."""
    placements = {(1, 3, 1): "steam", (1, 0, 1): "water"}
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if dx or dz:
                placements[(1 + dx, 3, 1 + dz)] = "rock"
                placements[(1 + dx, 0, 1 + dz)] = "rock"
    return placements


def _shell_less4(chem: Chemistry, placements: dict[tuple[int, int, int], str]):
    """Return shell-less 4x4x4 cells: air everywhere plus the placements."""
    cells = initial_cells(Config(4, 4, 4), chem)
    material = np.full((4, 4, 4), _name_id(chem, "air"), dtype=np.uint8)
    for coord, name in placements.items():
        material[coord] = _name_id(chem, name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


_WRAP_RUNNER: dict = {}


def _wrap_runner(chem):
    """Return the cached jitted vmapped move runner for this catalog (one compile, mail 369)."""
    fn = _WRAP_RUNNER.get(id(chem))
    if fn is None:

        def run(cells_in, key, phase):
            """Return the material grid for one seed at one traced phase."""
            return move_pass(cells_in, chem, key, phase).material

        fn = jax.jit(jax.vmap(run, in_axes=(None, 0, 0)))
        _WRAP_RUNNER[id(chem)] = fn
    return fn


def _wrap_batch(chem, cells) -> np.ndarray:
    """Return materials for 400 lanes: phases 0..7 by seeds 0..49, same keys as before."""
    keys = jnp.asarray(np.array([[0, seed] for _phase in range(8) for seed in range(50)], dtype=np.uint32))
    phases = jnp.asarray([phase for phase in range(8) for _seed in range(50)], dtype=jnp.int32)
    return np.asarray(_wrap_runner(chem)(cells, keys, phases))


def _assert_wrap_pair_stays(chem, cells, first_coord, first_id, second_coord, second_id) -> None:
    """Assert both materials stay put at seeds 0..2 of every phase (the old probe lanes)."""
    batch = _wrap_batch(chem, cells).reshape(8, 50, 4, 4, 4)[:, :3]
    assert np.all(batch[:, :, first_coord[0], first_coord[1], first_coord[2]] == first_id)
    assert np.all(batch[:, :, second_coord[0], second_coord[1], second_coord[2]] == second_id)


def _assert_no_face_wrap(chem, cells, material_id, axis) -> None:
    """Assert no lane puts the material on the zero face (400 lanes, all phases)."""
    batch = _wrap_batch(chem, cells)
    face = batch[:, 0] if axis == "x" else batch[:, :, :, 0]
    assert not np.any(face == material_id)


@pytest.mark.compiled
def test_move_no_toroidal_wrap_without_shell(chem: Chemistry) -> None:
    """No move crosses a wrap edge (0 <-> 3) on a shell-less 4-cube.

    Across all phases 0..7: sand at y=0 stays at y=0 (never wraps
    to y=3), steam at y=3 and water at y=0 never swap across the
    y wrap, and water at x=3 (steam at z=3) never reaches the
    x=0 (z=0) face. Jitted once over one 400-lane batch on the
    4-cube instead of 321 eager compiles on the 8-cube (mail 369
    row: 16.0 s, 321 compiles); phases, seeds, and asserts stay.
    """
    sand_id = _name_id(chem, "sand")
    air_id = _name_id(chem, "air")
    steam_id = _name_id(chem, "steam")
    water_id = _name_id(chem, "water")
    cells = _shell_less4(chem, {(1, 0, 1): "sand"})
    _assert_wrap_pair_stays(chem, cells, (1, 0, 1), sand_id, (1, 3, 1), air_id)
    cells = _shell_less4(chem, _toroidal_placements4())
    _assert_wrap_pair_stays(chem, cells, (1, 3, 1), steam_id, (1, 0, 1), water_id)
    _assert_no_face_wrap(chem, _shell_less4(chem, {(3, 1, 1): "water"}), water_id, "x")
    _assert_no_face_wrap(chem, _shell_less4(chem, {(1, 1, 3): "water"}), water_id, "z")
    _assert_no_face_wrap(chem, _shell_less4(chem, {(1, 1, 3): "steam"}), steam_id, "z")
