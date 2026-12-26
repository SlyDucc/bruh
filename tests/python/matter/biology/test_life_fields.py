"""Tests for the life, charge, and fields passes (ADR 0012, slice 5).

Exact cases run one pass at phase 0 on small grids. Life keys were
picked by an offline probe: the germination key makes the seed
draw fall below its chance at the seed cell with a water neighbor,
and the spread key makes a plant seed one face neighbor. Charge
and fields cases use hand-computed values from the pass formulas.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.biology.life import life_pass, stagger_ages
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.physics.charge import CHARGE_RATE_PER_S, MAX_CHARGE_COEFF, charge_pass
from evolutionary_neural_networks.matter.schema.base import ANY, DOWN, SELF, UP
from evolutionary_neural_networks.matter.signals.fields import (
    DIFFUSE_RATE_PER_S,
    MAX_DIFFUSE_COEFF,
    ODOR_HALF_LIFE_S,
    SOUND_HALF_LIFE_S,
    fields_pass,
)

pytestmark = pytest.mark.xdist_group("passes")

KEY_GERMINATE = 42
KEY_SPREAD = 225
KEY_ANY_TIE = 30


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


def _with_age(cells: Cells, updates: dict[tuple[int, int, int], int]) -> Cells:
    """Return cells with the given age values set."""
    age = np.array(cells.age)
    for coord, value in updates.items():
        age[coord] = value
    return cells.replace(age=jnp.asarray(age, dtype=jnp.uint8))


def _with_charge(cells: Cells, updates: dict[tuple[int, int, int], int]) -> Cells:
    """Return cells with the given charge values set."""
    charge = np.array(cells.charge)
    for coord, value in updates.items():
        charge[coord] = value
    return cells.replace(charge=jnp.asarray(charge, dtype=jnp.int8))


def _emit_chem(chem: Chemistry, rules: dict[str, tuple[str, int]]) -> Chemistry:
    """Return the catalog with the given slot 0 emit rules at chance 1.

    Each rule maps a source material name to the product material
    name and a direction constant from `matter.schema`. The temp
    range is open and no material is needed, so placement alone
    decides whether a rule fires.
    """
    product = np.array(chem.emit_product)
    direction = np.array(chem.emit_dir)
    chance = np.array(chem.emit_chance)
    need = np.array(chem.emit_need)
    need_below = np.array(chem.emit_need_below)
    temp_lo = np.array(chem.emit_temp_lo)
    temp_hi = np.array(chem.emit_temp_hi)
    for source, (made, arrow) in rules.items():
        row = _name_id(chem, source)
        product[row, 0] = _name_id(chem, made)
        direction[row, 0] = arrow
        chance[row, 0] = 1.0
        need[row, 0] = -1
        need_below[row, 0] = -1
        temp_lo[row, 0] = -np.inf
        temp_hi[row, 0] = np.inf
    return chem.replace(
        emit_product=jnp.asarray(product),
        emit_dir=jnp.asarray(direction),
        emit_chance=jnp.asarray(chance),
        emit_need=jnp.asarray(need),
        emit_need_below=jnp.asarray(need_below),
        emit_temp_lo=jnp.asarray(temp_lo),
        emit_temp_hi=jnp.asarray(temp_hi),
    )


@pytest.fixture(scope="module")
def life_jit4(chem: Chemistry):
    """Return life_pass jitted on the 4-cube (the spread key is probed at 4-cube indices)."""
    return jax.jit(lambda c, k, ph: life_pass(c, chem, k, ph))


def test_only_living_sources_emit_seeds_and_plants(chem: Chemistry) -> None:
    """Check all emit slots, including rules too rare for a short simulation."""
    products = np.asarray(chem.emit_product)
    for sources, product in ((("seed",), "plant"), (("plant",), "fruit"), (("fruit",), "seed")):
        rows, _ = np.where(products == _name_id(chem, product))
        assert set(rows) == {_name_id(chem, s) for s in sources}


def test_seed_germinates_with_water_neighbor(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 2, 3): "soil", (3, 3, 3): "seed"})
    cells = cells.replace(moisture=cells.moisture.at[3, 2, 3].set(jnp.uint8(120)))
    cells = _with_age(cells, {(3, 3, 3): 7})
    out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(KEY_GERMINATE), jnp.asarray(0, jnp.int32))
    assert int(out.material[3, 3, 3]) == _name_id(chem, "plant")
    assert int(out.age[3, 3, 3]) == 0


def test_seed_floating_over_water_stays_seed(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 2, 3): "water", (3, 3, 3): "seed", (4, 3, 3): "water"})
    out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(KEY_GERMINATE), jnp.asarray(0, jnp.int32))
    assert int(out.material[3, 3, 3]) == _name_id(chem, "seed")
    assert int(out.age[3, 3, 3]) == 1


def test_seed_without_water_neighbor_stays_seed(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 2, 3): "soil", (3, 3, 3): "seed"})
    out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(KEY_GERMINATE), jnp.asarray(0, jnp.int32))
    assert int(out.material[3, 3, 3]) == _name_id(chem, "seed")
    assert int(out.age[3, 3, 3]) == 1


def test_age_chain_and_cap(chem: Chemistry, canonical_pass_jits) -> None:
    plant_cap = int(chem.max_age[_name_id(chem, "plant")])
    fruit_cap = int(chem.max_age[_name_id(chem, "fruit")])
    cells = _cells_with(chem, 8, {(2, 2, 2): "plant", (3, 2, 2): "plant", (4, 2, 2): "fruit", (5, 2, 2): "rock"})
    cells = _with_age(
        cells, {(2, 2, 2): plant_cap - 2, (3, 2, 2): plant_cap - 1, (4, 2, 2): fruit_cap - 1, (5, 2, 2): 255}
    )
    out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    assert int(out.material[2, 2, 2]) == _name_id(chem, "plant") and int(out.age[2, 2, 2]) == plant_cap - 1
    assert int(out.material[3, 2, 2]) == _name_id(chem, "rot") and int(out.age[3, 2, 2]) == 0
    assert int(out.material[4, 2, 2]) == _name_id(chem, "rot") and int(out.age[4, 2, 2]) == 0
    assert int(out.material[5, 2, 2]) == _name_id(chem, "rock") and int(out.age[5, 2, 2]) == 255


def test_cell_that_ages_out_stops_burning(chem: Chemistry, canonical_pass_jits) -> None:
    """Rot and air cannot burn, so a burning cell that ages into them must not keep its burn ticks."""
    old = {(2, 2, 2): "plant", (4, 2, 2): "seed", (6, 2, 2): "fruit"}
    cells = _cells_with(chem, 8, {**old, (2, 4, 2): "plant"})
    cells = _with_age(cells, {coord: int(chem.max_age[_name_id(chem, name)]) - 1 for coord, name in old.items()})
    cells = cells.replace(burn=jnp.where(chem.burn_ticks[cells.material] > 0, jnp.uint8(9), cells.burn))
    out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    for coord, name in old.items():
        assert int(out.material[coord]) == _name_id(chem, "air" if name == "seed" else "rot")
        assert int(out.burn[coord]) == 0
    assert int(out.burn[2, 4, 2]) == 9


def test_rot_decomposes_into_soil_at_max_age(chem: Chemistry, canonical_pass_jits) -> None:
    """Rot one tick below its cap stays rot; rot at the cap returns to air with age 0 (ADR 0029)."""
    rot_cap = int(chem.max_age[_name_id(chem, "rot")])
    cells = _cells_with(chem, 8, {(2, 2, 2): "rot", (3, 2, 2): "rot"})
    cells = _with_age(cells, {(2, 2, 2): rot_cap - 2, (3, 2, 2): rot_cap - 1})
    out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    assert int(out.material[2, 2, 2]) == _name_id(chem, "rot") and int(out.age[2, 2, 2]) == rot_cap - 1
    assert int(out.material[3, 2, 2]) == _name_id(chem, "air") and int(out.age[3, 2, 2]) == 0


def test_light_column_shadow(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 6, 3): "rock"})
    out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    column = np.array(out.light[3, :, 3]).astype(np.float32)
    expected = np.array([0.0] * 6 + [1.0, 1.0], dtype=np.float32)
    np.testing.assert_array_equal(column, expected)
    plain = canonical_pass_jits["life"](
        initial_cells(Config(8, 8, 8), chem), jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32)
    )
    np.testing.assert_array_equal(np.array(plain.light[3, :, 3]).astype(np.float32), np.ones(8, dtype=np.float32))
    assert float(plain.light[3, 5, 3]) > float(out.light[3, 5, 3])


def test_light_water_attenuation(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 5, 3): "water", (3, 4, 3): "water"})
    out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    column = np.array(out.light[3, :, 3]).astype(np.float32)
    expected = np.array([0.64] * 4 + [0.8, 1.0, 1.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(column, expected, atol=2e-3)


def test_emit_any_never_overwrites_rock(chem: Chemistry, canonical_pass_jits) -> None:
    plant = (3, 3, 3)
    faces = [(4, 3, 3), (2, 3, 3), (3, 4, 3), (3, 2, 3), (3, 3, 4), (3, 3, 2)]
    cells = _cells_with(chem, 8, {plant: "plant", **{face: "rock" for face in faces}})
    for seed in range(5):
        out = canonical_pass_jits["life"](cells, jax.random.PRNGKey(seed), jnp.asarray(0, jnp.int32))
        np.testing.assert_array_equal(np.array(out.material), np.array(cells.material))


def test_plant_bears_fruit_and_fruit_spreads_seed_to_air(chem: Chemistry, life_jit4) -> None:
    cells = _cells_with(chem, 4, {(1, 0, 1): "soil", (1, 1, 1): "plant"})
    cells = cells.replace(moisture=cells.moisture.at[1, 0, 1].set(jnp.uint8(120)))
    out = life_jit4(cells, jax.random.PRNGKey(KEY_SPREAD), jnp.asarray(0, jnp.int32))
    material = np.array(out.material)
    assert int(material[1, 1, 1]) == _name_id(chem, "plant")
    assert int(np.sum(material == _name_id(chem, "fruit"))) == 1

    f_out = life_jit4(
        _cells_with(chem, 4, {(1, 1, 1): "fruit"}), jax.random.PRNGKey(KEY_SPREAD), jnp.asarray(0, jnp.int32)
    )
    f_mat = np.array(f_out.material)
    assert int(f_mat[1, 1, 1]) == _name_id(chem, "fruit")
    assert int(np.sum(f_mat == _name_id(chem, "seed"))) == 1


def test_stagger_ages_bounds_and_non_aging_zero(chem: Chemistry) -> None:
    placements = {(x, 2, z): "plant" for x in range(1, 7) for z in range(1, 5)}
    placements[(1, 1, 1)] = "soil"
    placements[(2, 1, 1)] = "rock"
    staggered = stagger_ages(_cells_with(chem, 8, placements), chem, seed=7, max_fraction=0.80)
    ages = np.asarray(staggered.age)
    plant_ages = [int(ages[x, 2, z]) for x in range(1, 7) for z in range(1, 5)]
    cap = int(int(chem.max_age[_name_id(chem, "plant")]) * 0.80)
    assert all(0 <= a < cap for a in plant_ages)
    assert len(set(plant_ages)) > 4
    assert int(ages[1, 1, 1]) == 0 and int(ages[2, 1, 1]) == 0


def test_stagger_ages_matches_eager_draws_for_each_seed_and_fraction(chem: Chemistry) -> None:
    cells = _cells_with(chem, 8, {(x, 2, z): "plant" for x in range(1, 7) for z in range(1, 7)})
    for seed, fraction in ((7, 0.8), (8, 0.8), (8, 0.3)):
        with jax.disable_jit():
            expected = stagger_ages(cells, chem, seed, fraction)
        actual = stagger_ages(cells, chem, seed, fraction)
        np.testing.assert_array_equal(actual.age, expected.age)


def test_charge_spreads_along_conductors_only(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(2, 2, 2): "chargedmetal", (3, 2, 2): "chargedmetal", (4, 2, 2): "rock"})
    cells = _with_charge(cells, {(2, 2, 2): 100, (4, 2, 2): 50})
    out = canonical_pass_jits["charge"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    coeff = min(CHARGE_RATE_PER_S * float(chem.tick_s), MAX_CHARGE_COEFF)
    source_expected = round(100 + coeff * (0 - 100))
    neighbor_expected = round(coeff * 100)
    assert int(out.charge[2, 2, 2]) == source_expected
    assert int(out.charge[3, 2, 2]) == neighbor_expected
    assert int(out.charge[4, 2, 2]) == 50
    assert int(out.material[4, 2, 2]) == _name_id(chem, "rock")


def test_charge_rounds_to_nearest_for_both_signs(chem: Chemistry, canonical_pass_jits) -> None:
    rng = np.random.default_rng(0)
    cells = initial_cells(Config(8, 8, 8), chem)
    shape = cells.material.shape
    kinds = [_name_id(chem, name) for name in ("water", "chargedmetal", "rock")]
    material = rng.choice(kinds, shape, p=[0.5, 0.4, 0.1])
    charge = rng.integers(-127, 128, shape)
    cells = cells.replace(material=jnp.asarray(material, jnp.uint8), charge=jnp.asarray(charge, jnp.int8))
    out = canonical_pass_jits["charge"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    conducts = np.asarray(chem.conducts)[material]
    coeff = min(CHARGE_RATE_PER_S * float(chem.tick_s), MAX_CHARGE_COEFF)
    expected = charge.astype(float)
    for cell in np.argwhere(conducts):
        for step in np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int))):
            near = tuple(cell + step)
            if min(near) >= 0 and max(near) < 8 and conducts[near]:
                expected[tuple(cell)] += coeff * (charge[near] - int(charge[tuple(cell)]))
    assert np.max(np.abs(np.asarray(out.charge) - expected)) <= 0.5 + 1e-4


def test_charged_metal_transforms_when_charge_nonzero(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 3, 3): "metal", (5, 3, 3): "metal"})
    cells = _with_charge(cells, {(3, 3, 3): 10})
    out = canonical_pass_jits["charge"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    assert int(out.material[3, 3, 3]) == _name_id(chem, "chargedmetal")
    assert int(out.charge[3, 3, 3]) == 0
    assert int(out.material[5, 3, 3]) == _name_id(chem, "metal")


def test_fields_single_source_exact_then_diffuses(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(2, 2, 2): "smoke"})
    pooled = float(chem.odor[_name_id(chem, "smoke")]) / 8.0
    first = canonical_pass_jits["fields"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    assert float(first.odor[1, 1, 1]) == pytest.approx(pooled, abs=1e-6)
    assert float(first.odor[2, 1, 1]) == 0.0
    second = canonical_pass_jits["fields"](first, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    tick_s = float(chem.tick_s)
    decay = 0.5 ** (tick_s / ODOR_HALF_LIFE_S)
    coeff = min(DIFFUSE_RATE_PER_S * tick_s, MAX_DIFFUSE_COEFF)
    source_expected = decay * (pooled + coeff * (0.0 - 6.0 * pooled)) + pooled
    neighbor_expected = decay * (coeff * pooled)
    assert float(second.odor[1, 1, 1]) == pytest.approx(source_expected, abs=1e-3)
    assert float(second.odor[2, 1, 1]) == pytest.approx(neighbor_expected, abs=1e-3)


def test_fields_decay_without_sources(chem: Chemistry, canonical_pass_jits) -> None:
    cells = initial_cells(Config(8, 8, 8), chem)
    cells = cells.replace(
        odor=jnp.full(cells.odor.shape, 1.0, dtype=jnp.bfloat16),
        sound=jnp.full(cells.sound.shape, 2.0, dtype=jnp.bfloat16),
    )
    out = canonical_pass_jits["fields"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    tick_s = float(chem.tick_s)
    odor_decay = 0.5 ** (tick_s / ODOR_HALF_LIFE_S)
    sound_decay = 0.5 ** (tick_s / SOUND_HALF_LIFE_S)
    np.testing.assert_allclose(np.array(out.odor).astype(np.float32), odor_decay, atol=2e-3)
    np.testing.assert_allclose(np.array(out.sound).astype(np.float32), 2.0 * sound_decay, atol=4e-3)


def test_fields_halved_tick_matches_after_same_seconds() -> None:
    """Halving tick_s and doubling the steps leaves decay-only odor close after 1 second.

    A uniform odor field has no diffusion term and no sources (air and
    the bedrock shell add no odor), so only the half-life decay acts.
    Probing gave 0.1206 after 20 steps at 0.05 seconds and 0.1221
    after 40 steps at 0.025 seconds, about 1.2 percent apart from
    bfloat16 storage rounding each tick. The tolerance allows 3
    percent relative and 0.005 absolute.
    """
    results = []
    for tick_s, steps in ((0.05, 20), (0.025, 40)):
        half_chem = compile_catalog(tick_s=tick_s)
        cells = initial_cells(Config(8, 8, 8), half_chem)
        cells = cells.replace(odor=jnp.full(cells.odor.shape, 1.0, dtype=jnp.bfloat16))
        fields_jit = jax.jit(lambda c, k, ph, chem=half_chem: fields_pass(c, chem, k, ph))
        for _ in range(steps):
            cells = fields_jit(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
        results.append(float(cells.odor[2, 2, 2]))
    assert results[1] == pytest.approx(results[0], rel=0.03, abs=0.005)


def test_emit_up_beats_down_into_same_empty(chem: Chemistry) -> None:
    tied = _emit_chem(chem, {"rock": ("seed", UP), "wood": ("plant", DOWN)})
    cells = _cells_with(tied, 8, {(3, 2, 3): "rock", (3, 4, 3): "wood"})
    out = jax.jit(lambda c, k: life_pass(c, tied, k, jnp.asarray(0, jnp.int32)))(cells, jax.random.PRNGKey(0))
    assert int(out.material[3, 3, 3]) == _name_id(chem, "seed")
    assert int(out.age[3, 3, 3]) == 0


def test_emit_any_plus_x_beats_minus_x(chem: Chemistry) -> None:
    """Under key 30 the +x any batch wins over -x into one shared air cell."""
    tied = _emit_chem(chem, {"rock": ("seed", ANY), "wood": ("plant", ANY)})
    cells = _cells_with(tied, 8, {(2, 3, 3): "rock", (4, 3, 3): "wood"})
    out = jax.jit(lambda c, k: life_pass(c, tied, k, jnp.asarray(0, jnp.int32)))(cells, jax.random.PRNGKey(KEY_ANY_TIE))
    assert int(out.material[3, 3, 3]) == _name_id(chem, "seed")


def test_emit_self_runs_after_incoming_up(chem: Chemistry) -> None:
    tied = _emit_chem(chem, {"air": ("seed", SELF), "rock": ("plant", UP)})
    cells = _cells_with(tied, 8, {(3, 2, 3): "rock"})
    out = jax.jit(lambda c, k: life_pass(c, tied, k, jnp.asarray(0, jnp.int32)))(cells, jax.random.PRNGKey(0))
    assert int(out.material[3, 3, 3]) == _name_id(chem, "plant")
    assert int(out.material[3, 2, 3]) == _name_id(chem, "rock")


@pytest.mark.slow
def test_life_fori_loop_compile_time_flat(chem: Chemistry) -> None:
    """The fori_loop life graph compiles in under 3 seconds and stays flat.

    The tick count is a traced argument, so the compiled graph is
    the same for 2 and 16 ticks. The 16 tick time must stay under
    3.0 seconds and within 1.0 second of the 2 tick time.
    Fast sibling: test_seed_germinates_with_water_neighbor (default life behavior).
    """
    cells = initial_cells(Config(8, 8, 8), chem)
    key = jax.random.PRNGKey(0)

    def run(n_ticks: int) -> Cells:
        def body(_index: int, carry: Cells) -> Cells:
            return life_pass(carry, chem, key, 0)

        return jax.lax.fori_loop(0, n_ticks, body, cells)

    times = {}
    for n_ticks in (2, 16):
        start = time.perf_counter()
        jax.jit(run).lower(n_ticks).compile()
        times[n_ticks] = time.perf_counter() - start
    assert times[16] < 3.0
    assert times[16] <= times[2] + 1.0


def test_charge_large_tick_stays_bounded_and_non_oscillatory() -> None:
    large_chem = compile_catalog(tick_s=0.2)
    cells = initial_cells(Config(8, 8, 8), large_chem)
    cm_id = _name_id(large_chem, "chargedmetal")
    cells = cells.replace(
        material=cells.material.at[1:-1, 1:-1, 1:-1].set(cm_id),
        charge=cells.charge.at[4, 4, 4].set(10),
    )
    step = jax.jit(lambda c: charge_pass(c, large_chem, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32)))
    for _ in range(4):
        cells = step(cells)
        arr = np.asarray(cells.charge)
        assert int(arr.min()) >= 0
        assert int(arr.max()) <= 10


def test_fields_large_tick_stays_monotone() -> None:
    large_chem = compile_catalog(tick_s=0.2)
    cells = initial_cells(Config(8, 8, 8), large_chem)
    odor = jnp.full(cells.odor.shape, 1.0, dtype=jnp.bfloat16).at[2, 2, 2].set(jnp.bfloat16(10.0))
    cells = cells.replace(odor=odor)
    out = jax.jit(lambda c: fields_pass(c, large_chem, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32)))(cells)
    decay = 0.5 ** (0.2 / ODOR_HALF_LIFE_S)
    arr = np.asarray(out.odor, dtype=np.float32)
    # With a 1/6 convex-combination cap, a 10.0 spike in a 1.0 field stays at least decay * 1.0.
    assert float(arr[2, 2, 2]) == pytest.approx(decay, rel=0.02)
    assert float(arr.min()) >= decay * 0.98
    assert float(arr.max()) <= decay * 10.0 * 1.02
