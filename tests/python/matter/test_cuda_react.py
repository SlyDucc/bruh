"""Replay ordered reaction rules, slot draws, and shifted boundary pairs against JAX on the same GPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _reference_harness_helpers import assert_pass_matches_reference, first_difference

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry.react import cuda_react_pass, react_pass
from sim import native

pytestmark = pytest.mark.xdist_group("passes")


def test_ordered_products_and_counters(cuda_library, chem):
    cells = initial_cells(Config(6, 4, 8), chem)
    material = jnp.zeros_like(cells.material).at[1::2].set(1)
    cells = cells.replace(
        material=material,
        age=jnp.full_like(cells.age, 15),
        moisture=jnp.full_like(material, 9),
        burn=jnp.full_like(cells.burn, 4),
        charge=jnp.full_like(cells.charge, -1),
        temp=jnp.full_like(cells.temp, 20).at[1, 0, 0].set(21),
    )
    # Both slots fire at 20. One cell above the inclusive limit leaves only slot two.
    chem = chem.replace(
        chance=chem.chance.at[0, 1].set(1),
        prod_a=chem.prod_a.at[0, 1].set(jnp.array([-1, 2])),
        prod_b=chem.prod_b.at[0, 1].set(jnp.array([3, 4])),
        temp_lo=chem.temp_lo.at[0, 1].set(20),
        temp_hi=chem.temp_hi.at[0, 1].set(jnp.array([20, 21])),
        charged_req=chem.charged_req.at[0, 1].set(1),
        burning_req=chem.burning_req.at[0, 1].set(1),
    )
    key = jax.random.PRNGKey(73)
    run = jax.jit(lambda c: cuda_react_pass(c, chem, key, 0))
    assert run.lower(cells).as_text().count("stablehlo.custom_call @sim_ticks(") == 1
    result = run(cells)
    with native.reference():
        expected = jax.jit(lambda c: react_pass(c, chem, key, 0))(cells)
    assert first_difference(result, expected) is None
    np.testing.assert_array_equal(result.material[:4, 0, 0], [2, 4, 0, 3])
    for field, keep in ((result.age, 15), (result.moisture, 9), (result.burn, 4)):
        np.testing.assert_array_equal(field[:4, 0, 0], [0, 0, keep, 0])


@pytest.mark.parametrize("x64", [False, True])
def test_reaction_draws_and_wrap_edges(cuda_library, chem, x64):
    """Populate every ordered pair so shifted seams and incorrect draw indices are observable."""
    rng = np.random.default_rng(72)
    cells = initial_cells(Config(14, 8, 10), chem)
    shape, rules = cells.material.shape, chem.chance.shape
    cells = cells.replace(
        material=jnp.asarray(rng.integers(0, rules[0], shape, dtype=np.uint8)),
        temp=jnp.asarray(rng.integers(18, 23, shape), cells.temp.dtype),
        charge=jnp.asarray(rng.integers(-1, 2, shape, dtype=np.int8)),
        burn=jnp.asarray(rng.integers(0, 2, shape, dtype=np.uint8)),
        moisture=None,
    )
    chem = chem.replace(
        chance=jnp.asarray(rng.random(rules), jnp.float32),
        prod_a=jnp.asarray(rng.integers(-1, rules[0], rules, dtype=np.int32)),
        prod_b=jnp.asarray(rng.integers(-1, rules[0], rules, dtype=np.int32)),
        temp_lo=jnp.full_like(chem.temp_lo, 18),
        temp_hi=jnp.full_like(chem.temp_hi, 21),
        charged_req=jnp.asarray(rng.integers(-1, 2, rules, dtype=np.int8)),
        burning_req=jnp.asarray(rng.integers(-1, 2, rules, dtype=np.int8)),
    )
    phases = jnp.arange(8, dtype=jnp.int32)
    keys = jax.random.split(jax.random.PRNGKey(5), 8)

    def run(fn):
        return jax.jit(jax.vmap(lambda key, phase: fn(cells, chem, key, phase)))(keys, phases)

    with jax.enable_x64(x64):
        with native.reference():
            expected = run(react_pass)
        assert first_difference(run(cuda_react_pass), expected) is None
        assert_pass_matches_reference(cuda_react_pass, react_pass, cells, chem, keys[0], scene="open")
