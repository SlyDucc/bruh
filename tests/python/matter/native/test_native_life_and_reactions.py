"""The Rust react, fire, and life passes against the JAX passes, bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _native_helpers import assert_same_cells, native_pass, random_cells, reference_pass

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES

pytestmark = pytest.mark.xdist_group("native_life")

REACT, FIRE, LIFE = (
    [pass_fn.__name__ for pass_fn in DEFAULT_PASSES].index(name) for name in ("react_pass", "fire_pass", "life_pass")
)
GRID = Config(12, 8, 16)
# XLA multiplies a light column of more than 16 rows in two runs.
TALL_GRID = Config(6, 32, 8)


def _compare(index, cells, chem, seed, tick=0):
    """Assert equal results and return them."""
    key = jax.random.PRNGKey(seed)
    after = reference_pass(index, cells, chem, key, tick)
    assert_same_cells(native_pass(index, cells, chem, key, tick), after, f"seed={seed} tick={tick}")
    return after


def _garden(chem, grid, seed):
    """Return cells in mild air with mostly air, plants, seeds, fruit, and water, and wet soil under many plants."""
    cells = random_cells(chem, grid, seed)
    names = ("air", "air", "air", "air", "plant", "seed", "fruit", "water")
    rng = np.random.default_rng(seed)
    choice = rng.choice([chem.names.index(name) for name in names], cells.material.shape).astype(np.uint8)
    shell = np.asarray(cells.material) == chem.names.index("bedrock")
    keep = shell | (rng.random(choice.shape) < 0.1)
    material = np.where(keep, np.asarray(cells.material), choice)
    soaked = np.roll(material == chem.names.index("plant"), -1, axis=1) & ~shell & (rng.random(choice.shape) < 0.7)
    return cells.replace(
        material=jnp.asarray(np.where(soaked, np.uint8(chem.names.index("soil")), material)),
        temp=jnp.asarray(rng.uniform(0, 45, choice.shape), jnp.bfloat16),
        moisture=jnp.where(soaked, jnp.uint8(100), cells.moisture),
    )


def _changed(before, after, field):
    return int(np.sum(np.asarray(getattr(before, field)) != np.asarray(getattr(after, field))))


def _busy_reactions(chem, seed):
    """Return chemistry with random reactions for a third of the pairs, so that every limit and both slots matter."""
    rng = np.random.default_rng(seed)
    shape, count = chem.chance.shape, len(chem.names)
    return chem.replace(
        prod_a=jnp.asarray(rng.integers(-1, count, shape), jnp.int32),
        prod_b=jnp.asarray(rng.integers(-1, count, shape), jnp.int32),
        chance=jnp.asarray(np.where(rng.random(shape) < 0.35, rng.random(shape), 0.0), jnp.float32),
        temp_lo=jnp.asarray(rng.choice([-np.inf, 20.0], shape), jnp.float32),
        temp_hi=jnp.asarray(rng.choice([400.0, np.inf], shape), jnp.float32),
        charged_req=jnp.asarray(rng.choice([-1, -1, 0, 1], shape), jnp.int8),
        burning_req=jnp.asarray(rng.choice([-1, -1, 0, 1], shape), jnp.int8),
    )


@pytest.mark.parametrize("patchy", [False, True])
def test_react_matches_in_every_phase(chem, patchy) -> None:
    for tick in range(8):
        cells = random_cells(chem, GRID, tick, patchy=patchy)
        assert _changed(cells, _compare(REACT, cells, _busy_reactions(chem, tick), tick, tick), "material") > 5


def test_react_matches_with_the_shipped_catalog(chem) -> None:
    fired = 0
    for tick in range(8):
        cells = random_cells(chem, GRID, tick)
        fired += _changed(cells, _compare(REACT, cells, chem, tick, tick), "material")
    assert fired > 0


@pytest.mark.parametrize("patchy", [False, True])
def test_fire_matches(chem, patchy) -> None:
    ignited = burned_out = dried = 0
    # Heats that are not round numbers show the order of the neighbor sum.
    heat = np.random.default_rng(0).uniform(0, 3000, len(chem.names))
    rules = chem.replace(burn_heat=jnp.asarray(heat, jnp.float32))
    for seed in range(4):
        cells = random_cells(chem, GRID, seed, patchy=patchy)
        cells = cells.replace(
            burn=jnp.where(cells.burn > 200, jnp.uint8(1), cells.burn), moisture=cells.moisture // (1 + 3 * (seed % 2))
        )
        after = _compare(FIRE, cells, rules if seed % 2 else chem, seed)
        ignited += int(np.sum((np.asarray(cells.burn) == 0) & (np.asarray(after.burn) > 0)))
        burned_out += _changed(cells, after, "material")
        dried += _changed(cells, after, "moisture")
    assert min(ignited, burned_out, dried) > 0


def test_fire_matches_without_flames(chem) -> None:
    cells = random_cells(chem, GRID, 5)
    cells = cells.replace(burn=jnp.zeros_like(cells.burn))
    assert _changed(cells, _compare(FIRE, cells, chem, 5), "burn") > 0


@pytest.mark.parametrize("grid", [GRID, TALL_GRID], ids=["wide", "tall"])
def test_life_matches(chem, grid) -> None:
    seed_id, plant, fruit = (chem.names.index(name) for name in ("seed", "plant", "fruit"))
    emitted = drained = aged = 0
    for seed in range(4):
        cells = _garden(chem, grid, seed)
        # Certain emits fill the batches, so that several sources claim one cell.
        rules = chem if seed % 2 else chem.replace(emit_chance=jnp.where(chem.emit_product >= 0, 0.9, 0.0))
        after = _compare(LIFE, cells, rules, seed)
        old, new = np.asarray(cells.material), np.asarray(after.material)
        emitted += int(np.sum((old != new) & np.isin(new, (seed_id, plant, fruit))))
        capacity = np.rint(np.asarray(chem.water_capacity)[new] * 255)
        drained += int(np.sum(np.asarray(after.moisture) < np.minimum(np.asarray(cells.moisture), capacity)))
        aged += int(np.sum((old != new) & (np.asarray(chem.age_into)[old] == new)))
    assert min(emitted, drained, aged) > 0


@pytest.mark.parametrize("needs", [False, True], ids=["crowded", "needs"])
def test_life_matches_for_every_direction_and_need(chem, needs) -> None:
    """The shipped catalog leaves some emit rules unused, so random tables cover the rest.

    Without needs most cells emit, so that several sources claim one cell in one slot.
    """
    rng = np.random.default_rng(0)
    shape, count = chem.emit_product.shape, len(chem.names)

    def table(values, dtype):
        return jnp.asarray(values, dtype)

    rules = chem.replace(
        emit_product=table(rng.integers(-1, count, shape), jnp.int32),
        emit_dir=table(rng.integers(0, 4, shape), jnp.int32),
        emit_chance=table(rng.choice([0.1, 0.4, 0.9], shape), jnp.float32),
        emit_need=table(
            np.where(rng.random(shape) < (0.5 if needs else 1.0), -1, rng.integers(0, count, shape)), jnp.int32
        ),
        emit_need_below=table(
            np.where(rng.random(shape) < (0.7 if needs else 1.0), -1, rng.integers(0, count, shape)), jnp.int32
        ),
        emit_min_light=table(rng.choice([0.0, 0.2 * needs], shape), jnp.float32),
        emit_need_moisture_below=table(rng.choice([0.0, 0.1 * needs], shape), jnp.float32),
        emit_consume_moisture_below=table(rng.random(shape) * 0.3, jnp.float32),
        emit_temp_lo=table(np.full(shape, -10.0), jnp.float32),
        emit_temp_hi=table(np.full(shape, 300.0), jnp.float32),
        empty=table(rng.random(count) < 0.4, jnp.bool_),
        transparency=table(rng.uniform(0.7, 1.0, count), jnp.float32),
    )
    for seed in range(3):
        cells = random_cells(chem, GRID, seed)
        assert _changed(cells, _compare(LIFE, cells, rules, seed), "material") > 100


@pytest.mark.parametrize("index", [REACT, FIRE, LIFE], ids=["react", "fire", "life"])
def test_matches_without_moisture(chem, index) -> None:
    cells = random_cells(chem, GRID, 7).replace(moisture=None)
    rules = _busy_reactions(chem, 7) if index == REACT else chem
    assert _changed(cells, _compare(index, cells, rules, 7), "material") > 0
