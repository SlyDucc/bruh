"""Check CUDA charge diffusion, rounding and material changes against the JAX reference on the same GPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _reference_harness_helpers import assert_pass_matches_reference, first_difference

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.physics.charge import charge_pass, cuda_charge_pass
from sim import native

pytestmark = pytest.mark.xdist_group("passes")


def test_charge_rounds_before_transform(cuda_library, chem):
    """At a coefficient of 1/8, the receivers get exactly ±0.5, ±1.5 and ±2.5 before rounding."""
    chem = chem.replace(tick_s=jnp.float32(1 / 24))
    cells = initial_cells(Config(6, 4, 12), chem)
    water, metal, product = (chem.names.index(name) for name in ("water", "metal", "chargedmetal"))
    material = np.full(cells.material.shape, chem.names.index("rock"), np.uint8)
    charge = np.zeros_like(material, dtype=np.int8)
    for x, receiver in ((0, water), (5, metal)):
        material[x, 0, ::2] = receiver
        material[x, 1, ::2] = water
        charge[x, 1, ::2] = [4, 12, 20, -4, -12, -20]
    charge[3, 3, 3] = -128
    cells = cells.replace(material=jnp.asarray(material), charge=jnp.asarray(charge))
    key = jax.random.PRNGKey(1)
    run = jax.jit(lambda c: cuda_charge_pass(c, chem, key, 0))
    assert run.lower(cells).as_text().count("stablehlo.custom_call @sim_ticks(") == 1
    result = run(cells)
    with native.reference():
        reference = jax.jit(lambda c: charge_pass(c, chem, key, 0))(cells)
    assert first_difference(result, reference) is None
    np.testing.assert_array_equal(result.charge[0, 0, ::2], [0, 2, 2, 0, -2, -2])
    np.testing.assert_array_equal(result.material[5, 0, ::2], [metal, product, product, metal, product, product])
    np.testing.assert_array_equal(result.charge[5, 0, ::2], 0)
    assert int(result.charge[3, 3, 3]) == -127


@pytest.mark.parametrize("tick_s", [0.0, 0.05, 0.2])
def test_charge_batched_replay(cuda_library, chem, tick_s):
    """Exercise all faces of non-cubic worlds, shared tables, and the large-tick diffusion cap."""
    chem = chem.replace(tick_s=jnp.float32(tick_s))
    rng = np.random.default_rng(91)
    base = initial_cells(Config(10, 6, 12), chem)
    cells = jax.tree.map(lambda x: jnp.stack([x, x, x]), base)
    water, metal, charged, rock = (chem.names.index(name) for name in ("water", "metal", "chargedmetal", "rock"))
    material = rng.choice(np.array([water, metal, charged, rock], np.uint8), size=cells.material.shape)
    charge = rng.integers(-128, 128, size=cells.material.shape, dtype=np.int8)
    # At the default coefficient these neighbors expose an extra rounding between the multiply and add.
    material[0] = rock
    material[0, 0, 0, :2] = material[0, -1, -1, -2:] = water
    charge[0, 0, 0, :2] = [-1, 9]
    charge[0, -1, -1, -2:] = [1, -9]
    cells = cells.replace(material=jnp.asarray(material), charge=jnp.asarray(charge))
    assert_pass_matches_reference(
        cuda_charge_pass, charge_pass, cells, chem, jax.random.PRNGKey(4), scene=f"charge-{tick_s}", batched=True
    )
