"""Tests for the react pass (ADR 0012, slice 3).

Exact cases run one react pass at phase 0 on an 8x8x8 grid. Phase 0
pairs along x, so (2, 3, 3) and (3, 3, 3) form one pair inside block
(1, 1, 1), with the x = 2 cell first. Keys are fixed by offline probe
so the pair draw fires; exact cases set both temperatures by hand
because both cells must meet the temperature limits.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.passes.react import react_pass
from evolutionary_neural_networks.matter.step import run_ticks

pytestmark = pytest.mark.xdist_group("passes")

KEY_FIRE = 13
# Single-draw react (brief 221 slice 4): key 4's first draw exceeds p and
# only fired via the removed second draw. Key 13's first draw is below p
# in both orientations (probed against react_pass).
KEY_LISTED_OIL = 13
KEY_TICK = 2


def _name_id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells_with(
    chem: Chemistry,
    placements: dict[tuple[int, int, int], str],
    temps: dict[tuple[int, int, int], float] | None = None,
    ages: dict[tuple[int, int, int], tuple[int, int]] | None = None,
    size: int = 8,
) -> Cells:
    """Return initial cubic cells of one size with materials, temps, and age and burn set."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    temp = np.array(cells.temp, dtype=np.float32)
    age = np.zeros(material.shape, dtype=np.uint8)
    burn = np.zeros(material.shape, dtype=np.uint8)
    for coord, name in placements.items():
        material[coord] = _name_id(chem, name)
    for coord, value in (temps or {}).items():
        temp[coord] = value
    for coord, (age_value, burn_value) in (ages or {}).items():
        age[coord] = age_value
        burn[coord] = burn_value
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp, dtype=jnp.bfloat16),
        age=jnp.asarray(age, dtype=jnp.uint8),
        burn=jnp.asarray(burn, dtype=jnp.uint8),
    )


def _shell_less_cells(chem: Chemistry, placements: dict[tuple[int, int, int], str], size: int = 8) -> Cells:
    """Return shell-less cubic cells of one size: air everywhere plus the placements."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.full(cells.material.shape, _name_id(chem, "air"), dtype=np.uint8)
    for coord, name in placements.items():
        material[coord] = _name_id(chem, name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def _expected_material(chem: Chemistry, placements: dict[tuple[int, int, int], str]) -> np.ndarray:
    """Return the expected material array: shell, air interior, placements."""
    return np.array(_cells_with(chem, placements).material)


def _pair_cells(first: str, second: str, temp: float = 800.0) -> dict[tuple[int, int, int], str]:
    """Return the x pair at (2, 3, 3) and (3, 3, 3) with names in pair order."""
    return {(2, 3, 3): first, (3, 3, 3): second}


def _pair_temps(temp: float = 800.0) -> dict[tuple[int, int, int], float]:
    """Return one temperature for both cells of the standard pair."""
    return {(2, 3, 3): temp, (3, 3, 3): temp}


def test_clay_and_fire_make_brick(chem: Chemistry, canonical_pass_jits) -> None:
    """Clay with fire at 800 degrees becomes brick, and fire stays fire.

    Only the clay cell changes, so only its age and burn reset; the
    fire cell keeps age and burn, and temperature and charge stay.
    """
    cells = _cells_with(
        chem,
        _pair_cells("clay", "fire"),
        _pair_temps(),
        ages={(2, 3, 3): (7, 5), (3, 3, 3): (9, 3), (5, 5, 5): (11, 2)},
    )
    out = canonical_pass_jits["react"](cells, jax.random.PRNGKey(KEY_FIRE), jnp.asarray(0, jnp.int32))
    expected = _expected_material(chem, _pair_cells("brick", "fire"))
    np.testing.assert_array_equal(np.array(out.material), expected)
    assert int(out.age[2, 3, 3]) == 0 and int(out.burn[2, 3, 3]) == 0
    assert int(out.age[3, 3, 3]) == 9 and int(out.burn[3, 3, 3]) == 3
    assert int(out.age[5, 5, 5]) == 11 and int(out.burn[5, 5, 5]) == 2
    np.testing.assert_array_equal(np.array(out.temp), np.array(cells.temp))
    np.testing.assert_array_equal(np.array(out.charge), np.array(cells.charge))


def test_sand_and_fire_make_glass(chem: Chemistry, canonical_pass_jits) -> None:
    """Sand with fire at 800 degrees becomes glass, and fire stays fire."""
    cells = _cells_with(chem, _pair_cells("sand", "fire"), _pair_temps())
    out = canonical_pass_jits["react"](cells, jax.random.PRNGKey(KEY_FIRE), jnp.asarray(0, jnp.int32))
    expected = _expected_material(chem, _pair_cells("glass", "fire"))
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_clay_below_temp_min_stays_clay(chem: Chemistry, canonical_pass_jits) -> None:
    """Clay below the minimum temperature does not react, even with hot fire.

    Both cells must be in range, so the 100-degree clay blocks it.
    """
    cells = _cells_with(
        chem,
        _pair_cells("clay", "fire"),
        temps={(2, 3, 3): 100.0, (3, 3, 3): 800.0},
        ages={(2, 3, 3): (7, 5)},
    )
    out = canonical_pass_jits["react"](cells, jax.random.PRNGKey(KEY_FIRE), jnp.asarray(0, jnp.int32))
    expected = _expected_material(chem, _pair_cells("clay", "fire"))
    np.testing.assert_array_equal(np.array(out.material), expected)
    assert int(out.age[2, 3, 3]) == 7 and int(out.burn[2, 3, 3]) == 5


def test_one_way_reaction_does_not_fire_in_reverse(chem: Chemistry, canonical_pass_jits) -> None:
    """Fire before clay in the pair does not make brick.

    The clay and fire reaction is one-way, so the reversed pair
    keeps both materials at the same temperatures and key.
    """
    cells = _cells_with(chem, _pair_cells("fire", "clay"), _pair_temps())
    out = canonical_pass_jits["react"](cells, jax.random.PRNGKey(KEY_FIRE), jnp.asarray(0, jnp.int32))
    expected = _expected_material(chem, _pair_cells("fire", "clay"))
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_two_way_reaction_fires_in_reverse(chem: Chemistry, canonical_pass_jits) -> None:
    """Oil before fire reacts as the mirror of the listed fire and oil pair.

    Listed (fire, oil) gives smoke and ash; reversed gives ash to
    the oil cell and smoke to the fire cell via the mirrored slot.
    """
    cells = _cells_with(chem, _pair_cells("oil", "fire"))
    out = canonical_pass_jits["react"](cells, jax.random.PRNGKey(KEY_FIRE), jnp.asarray(0, jnp.int32))
    expected = _expected_material(chem, _pair_cells("ash", "smoke"))
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_two_way_reaction_fires_as_listed(chem: Chemistry, canonical_pass_jits) -> None:
    """Fire before oil gives smoke and ash, as the catalog lists."""
    cells = _cells_with(chem, _pair_cells("fire", "oil"))
    out = canonical_pass_jits["react"](cells, jax.random.PRNGKey(KEY_LISTED_OIL), jnp.asarray(0, jnp.int32))
    expected = _expected_material(chem, _pair_cells("smoke", "ash"))
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_move_then_react_in_one_tick(chem: Chemistry, canonical_pass_jits) -> None:
    """One tick through the step loop moves the fire, then reacts clay with fire.

    Clay at (2, 2, 3) stays put; hot fire at (3, 3, 3) swaps to
    (2, 3, 3) carrying its temperature, so it sits at 800 degrees
    beside the clay. Phase 4 pairs along y; react makes brick.
    """
    cells = _cells_with(
        chem,
        {(2, 2, 3): "clay", (3, 3, 3): "fire"},
        temps={(2, 2, 3): 800.0, (3, 3, 3): 800.0},
    )
    tick_key = jax.random.PRNGKey(KEY_TICK)
    phase4 = jnp.asarray(4, jnp.int32)  # run_tick folds: move idx0 -> 64, react idx1 -> 65
    moved = canonical_pass_jits["move"](cells, jax.random.fold_in(tick_key, 64), phase4)
    out = canonical_pass_jits["react"](moved, jax.random.fold_in(tick_key, 65), phase4)
    expected = _expected_material(chem, {(2, 2, 3): "brick", (2, 3, 3): "fire"})
    np.testing.assert_array_equal(np.array(out.material), expected)


def _shell_mask(size: int) -> np.ndarray:
    """Return where a cubic grid of one size is on its outer shell."""
    index = np.arange(size)
    shell_x = (index == 0) | (index == size - 1)
    mask = np.zeros((size, size, size), dtype=bool)
    mask[shell_x, :, :] = True
    mask[:, shell_x, :] = True
    mask[:, :, shell_x] = True
    return mask


def test_bedrock_shell_survives_random_react_ticks(chem: Chemistry, canonical_pass_jits) -> None:
    """Eight phases on a random grid keep the shell and valid material ids.

    The interior is a seeded random mix at random temperatures;
    each phase pairs along a rotating axis with a rotating offset.
    """
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    temp = np.array(cells.temp, dtype=np.float32)
    names = ("air", "clay", "sand", "fire", "water", "oil", "steam", "rock")
    ids = np.array([_name_id(chem, name) for name in names], dtype=np.uint8)
    rng = np.random.default_rng(7)
    material[1:-1, 1:-1, 1:-1] = rng.choice(ids, size=(6, 6, 6))
    temp[1:-1, 1:-1, 1:-1] = rng.uniform(0.0, 900.0, size=(6, 6, 6))
    cells = cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp, dtype=jnp.bfloat16),
    )
    key = jax.random.PRNGKey(0)
    for phase in range(8):
        cells = canonical_pass_jits["react"](cells, jax.random.fold_in(key, phase), jnp.asarray(phase, jnp.int32))
    result = np.array(cells.material)
    shell = _shell_mask(8)
    assert np.all(result[shell] == _name_id(chem, "bedrock"))
    assert int(result.min()) >= 0 and int(result.max()) < len(chem.names)


def _assert_vmap_matches_canonical(
    chem: Chemistry, canonical_pass_jits, phases: tuple[int, ...], *, jit_vmap: bool
) -> None:
    """Assert vmapped react matches the canonical jit per phase, bit for bit.

    Mail 353/c552a0b: react must work on a traced phase (the pairing
    axis switch), covered here beside the canonical jitted loop on
    the canonical 8-cube; phases, keys, asserts unchanged (round 3
    S1). Mail 386 item 6 (2.4 s/139 compiles): the eager vmap storms,
    so the default jits the vmap; the slow sibling keeps the eager
    vmap over 0..7. Mail 389: the jitted vmap covers all 8 phases
    0..7, z offset bit included; the extra lanes are cheap.
    """
    cells = _cells_with(
        chem,
        _pair_cells("clay", "fire"),
        _pair_temps(),
        ages={(2, 3, 3): (7, 5), (3, 3, 3): (9, 3)},
    )
    keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(3), phase) for phase in phases])
    phase_arr = jnp.asarray(phases, dtype=jnp.int32)
    batched = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (len(phases),) + leaf.shape), cells)
    run_vmap = jax.vmap(lambda c, k, p: react_pass(c, chem, k, p), in_axes=(0, 0, 0))
    vmapped = jax.jit(run_vmap)(batched, keys, phase_arr) if jit_vmap else run_vmap(batched, keys, phase_arr)
    for lane, phase in enumerate(phases):
        eager = canonical_pass_jits["react"](cells, keys[lane], jnp.asarray(phase, jnp.int32))
        for field in ("material", "temp", "charge", "burn", "age"):
            np.testing.assert_array_equal(np.array(getattr(vmapped, field)[lane]), np.array(getattr(eager, field)))


def test_vmap_matches_eager_traced_phases(chem: Chemistry, canonical_pass_jits) -> None:
    """Vmapped react over phases 0..7 matches canonical jit (c552a0b). Fast sibling of slow eager all-phases test."""
    _assert_vmap_matches_canonical(chem, canonical_pass_jits, tuple(range(8)), jit_vmap=True)


@pytest.mark.slow
def test_vmap_matches_eager_all_phases(chem: Chemistry, canonical_pass_jits) -> None:
    """Vmapped react matches canonical jit at phases 0..7 via eager vmap (c552a0b). Slow sibling of fast traced test."""
    _assert_vmap_matches_canonical(chem, canonical_pass_jits, tuple(range(8)), jit_vmap=False)


@pytest.mark.slow
def test_react_fori_compile_time(chem: Chemistry) -> None:
    """A fori_loop over react_pass lowers fast and does not grow with ticks.

    Lowering (trace plus HLO) of the 2 tick graph must stay under
    3 seconds, and compiling 16 ticks within 1.5x compiling 2.
    Fast sibling: test_vmap_matches_eager_traced_phases (traced phases, default).
    """
    cells = initial_cells(Config(8, 8, 8), chem)
    key = jax.random.PRNGKey(0)

    def make_loop(n_ticks: int):
        """Return a jitted fori_loop over react_pass for one tick count."""

        def loop_fn(cells_in, key_in):
            def body(index, carry):
                return react_pass(carry, chem, key_in, index % 8)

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


def test_two_way_reaction_single_draw_symmetric_rate(chem: Chemistry) -> None:
    """Fire+oil in both orders fires at the compiled p, with one draw.

    Over 4000 seeded keys (prefix of the former 8000), each order
    must match the compiled slot chance within 0.025 and match the
    other within 0.025. Bound: each key is one Bernoulli(p) draw,
    so the standard error is sqrt(p(1-p)/n); at p = 0.095 (2.0/s,
    tick 0.05 s) and n = 4000 it is 0.0046, so 0.025 is 5.4 standard
    errors. A second draw would bias the rate by p(1-p) = 0.086
    (chance 1-(1-p)^2), over 13 standard errors past tolerance, so
    a biased draw still fails. Same keys, same single draw, and a
    mirrored slot with the same chance and limits make both fired
    indicators identical, so the difference assert is exact. Jitted
    on the canonical 8-cube (round 3 S1; mail 386 item 3, 40.1 s).
    """
    fire_id = _name_id(chem, "fire")
    oil_id = _name_id(chem, "oil")
    chance = float(chem.chance[fire_id, oil_id, 0])
    keys = jnp.stack([jax.random.PRNGKey(seed) for seed in range(4000)])
    batched = jax.jit(jax.vmap(lambda k, c: react_pass(c, chem, k, 0), in_axes=(0, None)))
    freqs = {}
    for first, second, product in (("fire", "oil", "smoke"), ("oil", "fire", "ash")):
        cells = _cells_with(chem, _pair_cells(first, second))
        out = batched(keys, cells)
        freqs[(first, second)] = float(jnp.mean(out.material[:, 2, 3, 3] == _name_id(chem, product)))
    for pair, freq in freqs.items():
        assert abs(freq - chance) <= 0.025, (pair, freq, chance)
    assert abs(freqs[("fire", "oil")] - freqs[("oil", "fire")]) <= 0.025


def test_react_no_toroidal_wrap_without_shell(chem: Chemistry) -> None:
    """Fire and water never react across a wrap edge on a shell-less 8-cube.

    Fire at the high face, water at the low face: no seed or phase
    may turn either to steam. Jitted 400-lane batch (round 3 S1).
    """
    steam_id = _name_id(chem, "steam")
    cases = (
        ((7, 1, 1), (0, 1, 1)),
        ((1, 7, 1), (1, 0, 1)),
        ((1, 1, 7), (1, 1, 0)),
    )
    # Vectorised per mail 353: one 400-lane batch axis instead of 1,200 eager calls.
    keys = jnp.tile(jnp.stack([jax.random.PRNGKey(seed) for seed in range(50)]), (8, 1))
    phases = jnp.repeat(jnp.arange(8, dtype=jnp.int32), 50)
    run = jax.jit(jax.vmap(lambda c, k, p: react_pass(c, chem, k, p), in_axes=(0, 0, 0)))
    reactions = 0
    for fire_coord, water_coord in cases:
        cells = _shell_less_cells(chem, {fire_coord: "fire", water_coord: "water"})
        batched = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (400,) + leaf.shape), cells)
        out = run(batched, keys, phases)
        reactions += int((out.material[(slice(None),) + fire_coord] == steam_id).sum())
        reactions += int((out.material[(slice(None),) + water_coord] == steam_id).sum())
    assert reactions == 0


def test_rate_two_react_pairs_odd_and_even_x_boundaries(chem: Chemistry) -> None:
    """Rate-2 react reaches odd and even x boundaries alike over 16 ticks.

    Twelve clay+fire pairs sit on odd boundaries (x=1|2, y=2..3) and
    twelve on even ones (x=2|3, y=4..5), all at 800 degrees. React
    runs alone at rate 2 so move and heat cannot displace the pairs,
    but run_tick must still advance its phase every tick so odd
    boundaries get their x-pairing phase. Neither may starve: before
    the fix the odd count was zero. Jitted scan once (mail 369).
    """
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    temp = np.array(cells.temp, dtype=np.float32)
    odd_coords = [(1, y, z) for y in (2, 3) for z in range(1, 7)]
    even_coords = [(2, y, z) for y in (4, 5) for z in range(1, 7)]
    for x, y, z in odd_coords:
        material[x, y, z] = _name_id(chem, "clay")
        material[x + 1, y, z] = _name_id(chem, "fire")
        temp[x, y, z] = 800.0
        temp[x + 1, y, z] = 800.0
    for x, y, z in even_coords:
        material[x, y, z] = _name_id(chem, "clay")
        material[x + 1, y, z] = _name_id(chem, "fire")
        temp[x, y, z] = 800.0
        temp[x + 1, y, z] = 800.0
    cells = cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp, dtype=jnp.bfloat16),
    )
    run = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 16, passes=(react_pass,), rates=(2,)))
    brick_id = _name_id(chem, "brick")
    odd_total = 0
    even_total = 0
    for seed in range(8):
        out = run(cells, jax.random.PRNGKey(seed))
        odd_total += sum(int(out.material[coord]) == brick_id for coord in odd_coords)
        even_total += sum(int(out.material[coord]) == brick_id for coord in even_coords)
    assert odd_total > 0
    assert even_total > 0
    assert odd_total * 4 >= even_total
