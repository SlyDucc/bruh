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
    _shell_less,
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


def _toroidal_placements() -> dict[tuple[int, int, int], str]:
    """Return steam-over-water placements ringed by rock on both wrap rows."""
    placements = {(3, 7, 3): "steam", (3, 0, 3): "water"}
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if dx or dz:
                placements[(3 + dx, 7, 3 + dz)] = "rock"
                placements[(3 + dx, 0, 3 + dz)] = "rock"
    return placements


_MOVE_PROBE_JIT: dict = {}
_MOVE_BATCH_JIT: dict = {}


def _move_probe_jit(chem):
    """Return the cached vmapped probe runner for this catalog object."""
    fn = _MOVE_PROBE_JIT.get(id(chem))
    if fn is None:

        def probe(cells_in, key, phase, coord):
            """Return both probed materials for one phase and seed."""
            out = move_pass(cells_in, chem, key, phase)
            return out.material[tuple(coord[i] for i in range(3))], out.material[tuple(coord[i + 3] for i in range(3))]

        fn = jax.jit(jax.vmap(probe, in_axes=(None, 0, 0, None)))
        _MOVE_PROBE_JIT[id(chem)] = fn
    return fn


def _move_batch_jit(chem):
    """Return the cached vmapped material-batch runner for this catalog object."""
    fn = _MOVE_BATCH_JIT.get(id(chem))
    if fn is None:

        def probe(cells_in, key, phase):
            """Return the material grid for one seed at one phase."""
            return move_pass(cells_in, chem, key, phase).material

        fn = jax.jit(jax.vmap(probe, in_axes=(None, 0, None)))
        _MOVE_BATCH_JIT[id(chem)] = fn
    return fn


def _assert_pair_stays(chem, cells, first, second) -> None:
    """Assert both wanted materials stay put across all phases and seeds."""
    first_coord, first_id = first
    second_coord, second_id = second
    seeds = np.asarray([seed for _phase in range(8) for seed in range(3)], dtype=np.uint32)
    phases = np.asarray([phase for phase in range(8) for _seed in range(3)], dtype=np.int32)
    keys = jnp.asarray(np.array([[0, seed] for seed in seeds], dtype=np.uint32))
    coord = jnp.asarray([*first_coord, *second_coord], dtype=jnp.int32)
    first_got, second_got = _move_probe_jit(chem)(cells, keys, jnp.asarray(phases), coord)
    for got, want in ((first_got, first_id), (second_got, second_id)):
        bad = np.nonzero(np.asarray(got) != want)[0]
        assert len(bad) == 0, (int(phases[bad[0]]), int(seeds[bad[0]]))


def _count_face_wraps(chem, cells, material_id, axis) -> int:
    """Count wrap crossings of one material onto the zero face over all phases and seeds."""
    keys = jnp.asarray(np.array([[0, seed] for seed in range(50)], dtype=np.uint32))
    wraps = 0
    for phase in range(8):
        batch = np.asarray(_move_batch_jit(chem)(cells, keys, jnp.asarray(phase, jnp.int32)))
        face = batch[:, 0] if axis == "x" else batch[:, :, :, 0]
        wraps += int(np.any(face == material_id, axis=(1, 2)).sum())
    return wraps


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
    _assert_pair_stays(chem, cells, ((3, 0, 3), sand_id), ((3, 7, 3), air_id))
    cells = _shell_less(chem, _toroidal_placements())
    _assert_pair_stays(chem, cells, ((3, 7, 3), steam_id), ((3, 0, 3), water_id))
    cells = _shell_less(chem, {(7, 3, 3): "water"})
    assert _count_face_wraps(chem, cells, water_id, "x") == 0
    cells = _shell_less(chem, {(3, 3, 7): "water"})
    assert _count_face_wraps(chem, cells, water_id, "z") == 0
    cells = _shell_less(chem, {(3, 3, 7): "steam"})
    assert _count_face_wraps(chem, cells, steam_id, "z") == 0
