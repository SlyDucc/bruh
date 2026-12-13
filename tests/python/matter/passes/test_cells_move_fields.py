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
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.passes.move import move_pass
from evolutionary_neural_networks.matter.step import run_tick

pytestmark = pytest.mark.xdist_group("passes")


def test_hot_water_falls_keeps_temp(chem: Chemistry, canonical_pass_jits) -> None:
    """Hot water over air falls and keeps temp 90 at its new cell."""
    cells = _cells_with_fields(chem, 8, {(3, 3, 3): "water"}, temps={(3, 3, 3): 90.0})
    out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(KEY_VERTICAL), jnp.asarray(0, jnp.int32))
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 2, 3): "water"}))
    assert float(out.temp[3, 2, 3]) == 90.0
    assert float(out.temp[3, 3, 3]) == float(cells.temp[3, 2, 3])


def test_burning_cell_falls_keeps_burn(chem: Chemistry, canonical_pass_jits) -> None:
    """A burning water cell that falls keeps burn 5 at its new cell."""
    cells = _cells_with_fields(chem, 8, {(3, 3, 3): "water"}, burns={(3, 3, 3): 5})
    out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(KEY_VERTICAL), jnp.asarray(0, jnp.int32))
    assert int(out.burn[3, 2, 3]) == 5
    assert int(out.burn[3, 3, 3]) == 0


def test_steam_rises_under_air(chem: Chemistry, canonical_pass_jits) -> None:
    """Steam under air rises into the air cell above it (density 0.6 vs 1.2)."""
    _, out = _run_move(chem, 8, {(3, 2, 3): "steam"}, KEY_VERTICAL, runner=canonical_pass_jits["move"])
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 3, 3): "steam"}))


def test_smoke_rises_under_air(chem: Chemistry, canonical_pass_jits) -> None:
    """Smoke under air rises into the air cell above it (density 1.0 vs 1.2)."""
    _, out = _run_move(chem, 8, {(3, 2, 3): "smoke"}, KEY_VERTICAL, runner=canonical_pass_jits["move"])
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 3, 3): "smoke"}))


def test_hot_air_rises_over_cold_air(chem: Chemistry, canonical_pass_jits) -> None:
    """Hot air under cold air swaps up: temp 200 ends above temp 0."""
    cells = _cells_with_fields(chem, 8, {(3, 2, 3): "air", (3, 3, 3): "air"}, temps={(3, 2, 3): 200.0, (3, 3, 3): 0.0})
    out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(KEY_VERTICAL), jnp.asarray(0, jnp.int32))
    assert float(out.temp[3, 3, 3]) == 200.0
    assert float(out.temp[3, 2, 3]) == 0.0


def test_gas_sideways_spread_in_air(chem: Chemistry, canonical_pass_jits) -> None:
    """Smoke and steam beside air exchange sideways with a probed key."""
    _, out = _run_move(chem, 8, {(3, 3, 3): "smoke"}, KEY_SMOKE_SIDEWAYS, runner=canonical_pass_jits["move"])
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(2, 3, 3): "smoke"}))
    _, out = _run_move(chem, 8, {(3, 3, 3): "steam"}, KEY_STEAM_SIDEWAYS, runner=canonical_pass_jits["move"])
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(2, 3, 3): "steam"}))


def test_temp_multiset_conserved_under_move(chem: Chemistry, canonical_pass_jits) -> None:
    """One move pass keeps the sorted temp array exact on a random grid."""
    cells = _random_field_cells(chem)
    out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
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
    no-rates result. Fast sibling: test_temp_multiset_conserved_under_move.
    """
    cells = _random_field_cells(chem)
    key = jax.random.PRNGKey(0)
    run_rate2 = jax.jit(lambda c, k, t: run_tick(c, chem, k, t, passes=(move_pass,), rates=(2,)))
    run_plain = jax.jit(lambda c, k, t: run_tick(c, chem, k, t, passes=(move_pass,)))
    skipped = run_rate2(cells, key, 1)
    for field in ("material", "temp", "charge", "burn", "age"):
        np.testing.assert_array_equal(np.array(getattr(skipped, field)), np.array(getattr(cells, field)))
    ran = run_rate2(cells, key, 0)
    plain = run_plain(cells, key, 0)
    for field in ("material", "temp", "charge", "burn", "age"):
        np.testing.assert_array_equal(np.array(getattr(ran, field)), np.array(getattr(plain, field)))


@pytest.mark.slow
def test_move_fori_compile_time(chem: Chemistry) -> None:
    """A fori_loop over move_pass lowers fast and does not grow with ticks.

    Timing splits trace plus HLO lowering from the XLA backend
    compile. Lowering the 2 tick graph must stay under 3 seconds,
    and the full compile of the 16 tick graph must stay within
    1.5 times the full compile of the 2 tick graph.
    Fast sibling: test_temp_multiset_conserved_under_move (default).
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


def test_deferred_perm_conserves_distinct_fields(chem: Chemistry, canonical_pass_jits) -> None:
    """Distinct temp, charge, burn, and age multisets survive 8 ticks.

    The corner helpers round-trip at traced block offsets first.
    Eight canonical move ticks (keys folded as `run_tick` folds
    them) then keep every field multiset exact (round 3 S1).
    """
    probe = jnp.asarray(np.arange(512, dtype=np.int32).reshape(8, 8, 8))
    for phase in (0, 7):
        offset = block_offset(jnp.asarray(phase, jnp.int32))
        np.testing.assert_array_equal(np.array(from_corners(to_corners(probe, offset), offset)), np.array(probe))
    cells = _distinct_field_cells(chem)
    key = jax.random.PRNGKey(5)
    eager = cells
    for tick in range(8):
        eager = canonical_pass_jits["move"](eager, jax.random.fold_in(key, tick * 16), jnp.asarray(tick, jnp.int32))
    assert np.any(np.array(eager.material) != np.array(cells.material))
    for field in ("material", "temp", "charge", "burn", "age"):
        before = np.sort(np.array(getattr(cells, field), dtype=np.float32).ravel())
        after = np.sort(np.array(getattr(eager, field), dtype=np.float32).ravel())
        np.testing.assert_array_equal(after, before)


def _run_golden_ticks(chem: Chemistry, canonical_pass_jits, n_ticks: int) -> None:
    """Run `n_ticks` move passes and compare every tick with the pinned golden snapshot."""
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
    run = canonical_pass_jits["move"]
    keys = jax.random.split(jax.random.PRNGKey(123), 16)
    for t in range(n_ticks):
        cells = run(cells, keys[t], jnp.asarray(t, jnp.int32))
        jax.block_until_ready(cells.material)
        for field in ("material", "temp", "charge", "burn", "age"):
            want = golden[field][t]
            got = np.asarray(getattr(cells, field))
            if want.dtype.kind == "V":
                got, want = got.view(np.uint16), want.view(np.uint16)
            np.testing.assert_array_equal(got, want)


def test_move_pass_matches_perf3_golden(chem: Chemistry, canonical_pass_jits) -> None:
    """Packed-payload move matches the pinned snapshot for ticks 0..7 (every phase once).

    Round 3 row: the full 16-tick golden took 1.3 s cold / 1.4 s warm
    with 0.0 s warm compile, so the cost is 16 pass executions, not
    compiles. Eight ticks still cover phases 0..7 (tick index is the
    phase) and keep every per-tick field assert. The remaining ticks
    8..15 run in the slow sibling.
    Slow sibling: test_move_pass_matches_perf3_golden_full_slow (full 16 ticks).
    """
    _run_golden_ticks(chem, canonical_pass_jits, 8)


@pytest.mark.slow
def test_move_pass_matches_perf3_golden_full_slow(chem: Chemistry, canonical_pass_jits) -> None:
    """The full 16-tick golden sweep, byte for byte as before (round 3: 1.3 s cold / 1.4 s warm).

    Fast sibling: test_move_pass_matches_perf3_golden (default, ticks 0..7).
    """
    _run_golden_ticks(chem, canonical_pass_jits, 16)


def _toroidal_placements8() -> dict[tuple[int, int, int], str]:
    """Return steam-over-water placements ringed by rock on both wrap rows of an 8-cube."""
    placements = {(1, 7, 1): "steam", (1, 0, 1): "water"}
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if dx or dz:
                placements[(1 + dx, 7, 1 + dz)] = "rock"
                placements[(1 + dx, 0, 1 + dz)] = "rock"
    return placements


def _shell_less8(chem: Chemistry, placements: dict[tuple[int, int, int], str]):
    """Return shell-less 8x8x8 cells: air everywhere plus the placements."""
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.full((8, 8, 8), _name_id(chem, "air"), dtype=np.uint8)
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


_ALL_PHASES = tuple(range(8))
_ALL_SEEDS = tuple(range(50))


def _wrap_batch(chem, cells, phases=_ALL_PHASES, seeds=_ALL_SEEDS) -> np.ndarray:
    """Return materials shaped (len(phases), len(seeds), 8, 8, 8); default is the full 400-lane sweep."""
    keys = jnp.asarray(np.array([[0, seed] for _phase in phases for seed in seeds], dtype=np.uint32))
    phase_arr = jnp.asarray([phase for phase in phases for _seed in seeds], dtype=jnp.int32)
    return np.asarray(_wrap_runner(chem)(cells, keys, phase_arr)).reshape(len(phases), len(seeds), 8, 8, 8)


def _assert_wrap_pair_stays(chem, cells, first_coord, first_id, second_coord, second_id, phases, seeds) -> None:
    """Assert both materials stay put at every given (phase, seed) lane."""
    batch = _wrap_batch(chem, cells, phases, seeds)
    assert np.all(batch[:, :, first_coord[0], first_coord[1], first_coord[2]] == first_id)
    assert np.all(batch[:, :, second_coord[0], second_coord[1], second_coord[2]] == second_id)


def _assert_no_face_wrap(chem, cells, material_id, axis, phases, seeds) -> None:
    """Assert no given lane puts the material on the zero face of `axis`."""
    batch = _wrap_batch(chem, cells, phases, seeds)
    face = batch[:, :, 0] if axis == "x" else batch[:, :, :, :, 0]
    assert not np.any(face == material_id)


def _check_no_wrap(chem: Chemistry, y_lanes, x_lanes, water_z_lanes, steam_z_lanes) -> None:
    """Assert no move crosses a wrap edge on a shell-less 8-cube at the given lanes."""
    sand_id = _name_id(chem, "sand")
    air_id = _name_id(chem, "air")
    steam_id = _name_id(chem, "steam")
    water_id = _name_id(chem, "water")
    cells = _shell_less8(chem, {(1, 0, 1): "sand"})
    _assert_wrap_pair_stays(chem, cells, (1, 0, 1), sand_id, (1, 7, 1), air_id, *y_lanes)
    cells = _shell_less8(chem, _toroidal_placements8())
    _assert_wrap_pair_stays(chem, cells, (1, 7, 1), steam_id, (1, 0, 1), water_id, *y_lanes)
    _assert_no_face_wrap(chem, _shell_less8(chem, {(7, 1, 1): "water"}), water_id, "x", *x_lanes)
    z_rocks = {(0, 1, 7): "rock", (2, 1, 7): "rock"}
    _assert_no_face_wrap(chem, _shell_less8(chem, {**z_rocks, (1, 1, 7): "water"}), water_id, "z", *water_z_lanes)
    _assert_no_face_wrap(chem, _shell_less8(chem, {**z_rocks, (1, 1, 7): "steam"}), steam_id, "z", *steam_z_lanes)


def test_move_no_toroidal_wrap_without_shell(chem: Chemistry) -> None:
    """No move crosses a wrap edge (0 <-> 7) on a shell-less 8-cube, at discriminating lanes only.

    Round 3 row: 56.3 s cold / 60.8 s warm with 0.1 s warm compile,
    i.e. pure execution of the 400-lane vmap at -O0. A wrap pair on
    an axis exists only at phases whose offset bit for that axis is
    set (`block_valid_axes` gates the last block exactly then), so
    lanes at other phases cannot bite. Lane choice per edge:

    - y edges (sand fall, steam/water swap): phases (2, 7) have
      oy=1; the vertical rule is seed-independent (density order
      only; the mirror preserves dy), so seeds (0, 1) bite at every
      lane. Phase 7 also covers all-offset rolls.
    - water x=7 -> x=0: phase 3 (ox=1, oy=1). oy=1 keeps water the
      lower vertical corner, so no vertical fall marks it moved
      before the sideways try. Sideways needs the spread draw
      (< 0.63 chance); seeds 0..7 make a no-bite lane set a
      0.37**8 event.
    - water z=7 -> z=0: phase 6 (oz=1, oy=1), same reasoning, plus
      rock at (0, 1, 7) and (2, 1, 7). Sideways tries x swaps before
      z swaps with one shared draw per corner, so an x swap into air
      would mark the cell moved and pre-empt the z try; the solid
      rock neighbours block the x swaps, leaving the z swap as the
      first viable try. Only the water end can source it (a liquid
      into lighter air), so it fires with the spread chance, about
      63% per seed; seeds 0..7 make a no-bite set 0.37**8 (0.04%).
    - steam z=7 -> z=0: phase 4 (oz=1, oy=0), with the same rock
      neighbours. oy=0 keeps steam the upper corner over denser
      air, so no vertical rise pre-empts the sideways try; either
      gas end's draw (< 0.63) can fire the gas-gas swap, so about
      86% per seed (1 - 0.37**2). Seeds 0..3 make a no-bite set
      0.37**8 again (0.04%, two draws per seed).

    The full 400-lane sweep (all phases, seeds 0..49, original
    asserts) stays in the slow sibling.
    """
    y_lanes = ((2, 7), (0, 1))
    _check_no_wrap(chem, y_lanes, ((3,), tuple(range(8))), ((6,), tuple(range(8))), ((4,), (0, 1, 2, 3)))


@pytest.mark.slow
def test_move_no_toroidal_wrap_without_shell_full_sweep(chem: Chemistry) -> None:
    """The original 400-lane sweep: all phases 0..7 by seeds 0..49, same asserts (round 3: 56.3 s cold).

    Fast sibling: test_move_no_toroidal_wrap_without_shell (default,
    discriminating lanes only; see its docstring for the selection).
    """
    full = (_ALL_PHASES, _ALL_SEEDS)
    _check_no_wrap(chem, full, full, full, full)
