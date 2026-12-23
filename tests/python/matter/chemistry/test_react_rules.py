"""Check every contact reaction rule against a plain loop over pairs, with random reaction tables."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.chemistry.react import react_pass

pytestmark = pytest.mark.xdist_group("passes")

KINDS = 5


def _random_tables(chem: Chemistry, rng: np.random.Generator) -> Chemistry:
    """Return reactions between the first few materials that always or never pass their draw."""
    shape = chem.chance.shape
    inside = np.zeros(shape, bool)
    inside[:KINDS, :KINDS] = True
    return chem.replace(
        chance=jnp.asarray(inside & (rng.random(shape) < 0.8), jnp.float32),
        prod_a=jnp.asarray(rng.integers(-1, KINDS, shape), jnp.int32),
        prod_b=jnp.asarray(rng.integers(-1, KINDS, shape), jnp.int32),
        temp_lo=jnp.asarray(rng.choice([-np.inf, 20.0, 50.0], shape), jnp.float32),
        temp_hi=jnp.asarray(rng.choice([np.inf, 50.0, 80.0], shape), jnp.float32),
        charged_req=jnp.asarray(rng.choice([-1, -1, 0, 1], shape), jnp.int8),
        burning_req=jnp.asarray(rng.choice([-1, -1, 0, 1], shape), jnp.int8),
    )


def _expected_material(cells, chem: Chemistry, phase: int) -> np.ndarray:
    """Return the material after the first matching slot of each pair fires, one pair at a time."""
    material, temp, charge, burn = (np.asarray(f) for f in (cells.material, cells.temp, cells.charge, cells.burn))
    out = material.astype(int)
    axis, offset = phase % 3, phase >> (phase % 3) & 1
    for first in np.ndindex(material.shape):
        second = tuple(c + (i == axis) for i, c in enumerate(first))
        if first[axis] % 2 != offset or second[axis] >= material.shape[axis]:
            continue
        pair = [first, second]
        for slot in range(chem.chance.shape[2]):
            rule = (material[first], material[second], slot)
            wants = ((chem.charged_req[rule], charge), (chem.burning_req[rule], burn))
            if (
                chem.chance[rule] == 1.0
                and all(chem.temp_lo[rule] <= temp[cell] <= chem.temp_hi[rule] for cell in pair)
                and all(want == -1 or (field[cell] != 0) == want for want, field in wants for cell in pair)
            ):
                for cell, product in zip(pair, (chem.prod_a[rule], chem.prod_b[rule]), strict=True):
                    out[cell] = material[cell] if product < 0 else product
                break
    return out


def test_react_pass_follows_every_rule(chem: Chemistry) -> None:
    rng = np.random.default_rng(0)
    probe = _random_tables(chem, rng)
    probe_np = jax.tree.map(np.asarray, probe)
    run = jax.jit(lambda cells, phase: react_pass(cells, probe, jax.random.PRNGKey(0), phase))
    changes = 0
    for phase in range(8):
        cells = initial_cells(Config(8, 6, 10), chem)
        shape = cells.material.shape
        cells = cells.replace(
            material=jnp.asarray(rng.integers(0, KINDS, shape), jnp.uint8),
            temp=jnp.asarray(rng.choice([20.0, 50.0, 80.0], shape), jnp.bfloat16),
            charge=jnp.asarray(rng.choice([0, 0, 5, -3], shape), jnp.int8),
            burn=jnp.asarray(rng.choice([0, 0, 1], shape), jnp.uint8),
            age=jnp.asarray(rng.integers(1, 255, shape), jnp.uint8),
            moisture=jnp.asarray(rng.integers(1, 255, shape), jnp.uint8),
        )
        out = run(cells, jnp.int32(phase))
        expected = _expected_material(cells, probe_np, phase)
        np.testing.assert_array_equal(out.material, expected)
        changed = expected != np.asarray(cells.material)
        changes += changed.sum()
        for name in ("age", "burn", "moisture"):
            np.testing.assert_array_equal(getattr(out, name), np.where(changed, 0, getattr(cells, name)))
        for name in ("temp", "charge"):
            np.testing.assert_array_equal(getattr(out, name), getattr(cells, name))
    assert changes > 200
