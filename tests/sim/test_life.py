"""Check standalone life operations without an external reference checkout."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim.biology.life import life_pass
from sim.biology.life.aging import advance_age
from sim.biology.life.emit import apply_emits
from sim.biology.life.light import column_light
from sim.cells import Config, initial_cells
from sim.chemistry import compile_catalog


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def test_age_caps_and_resets_only_expired_cells(chem):
    cells = initial_cells(Config(4, 6, 4), chem)
    plant, rot = (chem.names.index(name) for name in ("plant", "rot"))
    site = (1, 2, 1)
    cells = cells.replace(
        material=cells.material.at[site].set(plant),
        age=cells.age.at[site].set(int(chem.max_age[plant]) - 1).at[2, 2, 2].set(255),
        burn=jnp.full_like(cells.burn, 9),
    )
    material, age, burn = jax.jit(lambda c: advance_age(c, chem))(cells)
    assert material.dtype == age.dtype == burn.dtype == jnp.uint8
    assert (material[site], age[site], burn[site]) == (rot, 0, 0)
    assert age[2, 2, 2] == 255 and age[1, 1, 1] == 1 and burn[1, 1, 1] == 9


@pytest.mark.parametrize("height", [1, 2, 5, 8])
def test_column_light_starts_below_top_shell(chem, height):
    air, rock, water = (chem.names.index(name) for name in ("air", "rock", "water"))
    columns = jnp.full((2, 1, height, 1), air, dtype=jnp.uint8).at[:, :, -1, :].set(rock)
    if height > 2:
        columns = columns.at[1, :, -2, :].set(water)
    light = jax.jit(jax.vmap(lambda m: column_light(m, chem)))(columns)
    expected = jnp.ones_like(columns, dtype=jnp.bfloat16).at[1, :, :-2, :].set(0.8)
    np.testing.assert_array_equal(light, expected, strict=True)


def test_emit_uses_supplied_fields_and_leaves_moisture_uncapped(chem):
    seed, soil, plant = (chem.names.index(name) for name in ("seed", "soil", "plant"))
    cells = initial_cells(Config(4, 6, 4), chem)
    site, below = (1, 2, 1), (1, 1, 1)
    snapshot = cells.material.at[site].set(seed).at[below].set(soil).astype(jnp.int32)
    cells = cells.replace(moisture=jnp.full_like(cells.material, 255), burn=jnp.full_like(cells.burn, 7))
    ages = jnp.full_like(cells.age, 12)
    light = jnp.stack([cells.light, jnp.ones_like(cells.light)])
    keys = jax.random.split(jax.random.key(2), 2)

    def emit(c, key, sunlight, chance):
        tables = chem.replace(emit_chance=chem.emit_chance.at[seed, 0].set(chance))
        return apply_emits(c, tables, key, snapshot, ages, sunlight)

    run = jax.jit(jax.vmap(emit, (None, 0, 0, None)))
    material, age, burn, moisture = run(cells, keys, light, jnp.float32(1))
    assert material.dtype == jnp.int32
    assert age.dtype == burn.dtype == moisture.dtype == jnp.uint8
    np.testing.assert_array_equal(material[:, *site], [seed, plant])
    np.testing.assert_array_equal(age[:, *site], [12, 0])
    np.testing.assert_array_equal(burn[:, *site], [7, 0])
    np.testing.assert_array_equal(moisture[:, *below], [255, 237])
    assert run(cells.replace(moisture=None), keys, light, jnp.float32(1))[3] is None

    tables = chem.replace(emit_chance=chem.emit_chance.at[seed, 0].set(1))
    state = cells.replace(material=snapshot.astype(jnp.uint8))
    tick = jax.jit(lambda c: life_pass(c, tables, keys[1], 0)).lower(state)
    assert tick.as_text().count("custom_call @sim_ticks(") == 1
    updated = tick.compile()(state)
    assert updated.material[site] == plant and updated.moisture[below] == 178
