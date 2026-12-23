"""Check every fire rule against a plain loop over the cells of a random dense grid."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.chemistry.fire import AUTO_IGNITE_TEMP, MAX_BURN_TEMP, fire_pass

pytestmark = pytest.mark.xdist_group("passes")

FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
DRY_PER_PASS = 24


def _cells(chem: Chemistry, seed: int):
    """Return a grid of fuels, fire, rock and air with mixed heat, moisture and burn ticks."""
    rng = np.random.default_rng(seed)
    cells = initial_cells(Config(8, 8, 8), chem)
    shape = cells.material.shape
    names = ("wood", "plant", "oil", "seed", "fire", "rock", "air")
    material = rng.choice([chem.names.index(name) for name in names], shape)
    burning = (np.asarray(chem.burn_ticks)[material] > 0) & (rng.random(shape) < 0.3)
    temps = [20.0, AUTO_IGNITE_TEMP - 2.0, AUTO_IGNITE_TEMP, AUTO_IGNITE_TEMP + 2.0, MAX_BURN_TEMP - 8.0]
    return cells.replace(
        material=jnp.asarray(material, jnp.uint8),
        burn=jnp.asarray(np.where(burning, rng.integers(1, 4, shape), 0), jnp.uint8),
        temp=jnp.asarray(rng.choice(temps, shape, p=[0.6, 0.1, 0.1, 0.1, 0.1]), jnp.bfloat16),
        moisture=jnp.asarray(rng.choice([0, 10, 60, 130, 250], shape), jnp.uint8),
    )


def _expected(cells, chem: Chemistry, draws: np.ndarray):
    """Return `(material, temp, burn, moisture)` from the written rules, one cell at a time."""
    material, burn, moisture = (np.array(field) for field in (cells.material, cells.burn, cells.moisture))
    temp = np.asarray(cells.temp, dtype=np.float32)
    burn_heat = np.asarray(chem.burn_heat) * float(chem.tick_s)
    out = material.copy(), temp.copy(), burn.astype(int), moisture.astype(int)
    for cell in np.ndindex(material.shape):
        near = [tuple(np.add(cell, face)) for face in FACES]
        fires = [n for n in near if min(n) >= 0 and max(n) < 8 and burn[n] > 0]
        kind, burning = material[cell], burn[cell] > 0
        heat = temp[cell] + sum(burn_heat[material[n]] for n in fires)
        if burning and burn_heat[kind] > 0:
            heat = min(max(heat + burn_heat[kind], chem.start_temp[kind]), MAX_BURN_TEMP)
        out[1][cell] = heat
        lit = bool(fires) or temp[cell] >= AUTO_IGNITE_TEMP
        damp = max(0.0, 1.0 - 2.0 * moisture[cell] / 255.0)
        if burning:
            out[2][cell] -= 1
        elif chem.burn_ticks[kind] > 0 and lit and draws[cell] < chem.flammability[kind] * damp:
            out[2][cell] = chem.burn_ticks[kind]
        if burning and out[2][cell] == 0:
            out[0][cell] = max(int(chem.burn_into[kind]), chem.names.index("air"))
            out[3][cell] = 0
        elif lit or out[2][cell] > 0:
            out[3][cell] = max(0, int(moisture[cell]) - DRY_PER_PASS)
    return out


def test_fire_pass_follows_every_rule(chem: Chemistry) -> None:
    # Likely ignition exercises the damping, and oil without a product must fall back to air.
    probe = chem.replace(
        flammability=jnp.where(chem.flammability > 0, jnp.float32(0.7), 0.0),
        burn_into=chem.burn_into.at[chem.names.index("oil")].set(-1),
    )
    probe_np = jax.tree.map(np.asarray, probe)
    run = jax.jit(lambda cells, key: fire_pass(cells, probe, key, 0))
    for seed in range(3):
        cells, key = _cells(probe, seed), jax.random.PRNGKey(seed)
        out = run(cells, key)
        draws = np.asarray(jax.random.uniform(key, cells.material.shape))
        material, temp, burn, moisture = _expected(cells, probe_np, draws)
        np.testing.assert_array_equal(out.material, material)
        np.testing.assert_array_equal(out.burn, burn)
        np.testing.assert_array_equal(out.moisture, moisture)
        # One bfloat16 step is at most 1/128 of the value.
        np.testing.assert_allclose(np.asarray(out.temp, dtype=np.float32), temp, rtol=1 / 128)
        for name in ("age", "charge"):
            np.testing.assert_array_equal(getattr(out, name), getattr(cells, name))


def test_fire_pass_runs_without_moisture(chem: Chemistry) -> None:
    """A grid without a moisture field burns as if every cell is dry."""
    cells = _cells(chem, 0)
    dry = fire_pass(cells.replace(moisture=jnp.zeros_like(cells.moisture)), chem, jax.random.PRNGKey(0), 0)
    bare = fire_pass(cells.replace(moisture=None), chem, jax.random.PRNGKey(0), 0)
    assert bare.moisture is None
    np.testing.assert_array_equal(bare.burn, dry.burn)
    np.testing.assert_array_equal(bare.material, dry.material)
