"""Check the Z3 translation against JAX on fixed inputs, because the proofs depend on it."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import z3
from _jaxpr_z3 import constants, symbols, translate

from evolutionary_neural_networks.matter.fluids import parcels
from sim import native

support = native.reference_module("physics.support")


def _value(term) -> int:
    term = z3.simplify(term)
    return int(z3.is_true(term)) if z3.is_bool(term) else term.as_long()


def _assert_same(function, *inputs) -> None:
    """Compare raw bits, because Z3 bit-vectors have no sign."""
    outputs, in_range = translate(function, *map(constants, inputs))
    assert not in_range
    expected = jax.tree.leaves(function(*map(jnp.asarray, inputs)))
    for terms, array in zip(outputs, expected, strict=True):
        array = np.asarray(array)
        unsigned = array.view(f"u{array.itemsize}") if array.dtype != np.bool_ else array
        np.testing.assert_array_equal([_value(term) for term in terms.ravel()], unsigned.ravel())


@pytest.mark.parametrize("seed", range(3))
def test_translation_matches_jax_on_support_code(seed):
    rng = np.random.default_rng(seed)
    solid = rng.random((3, 6, 3)) < 0.6
    distance = np.where(rng.random(solid.shape) < 0.3, 0, 1000).astype(np.int16)

    def program(distance, solid):
        word = support._pack_columns(solid)
        flooded = support._upward_flood_u32(word & jnp.uint32(5), *support._run_masks(word, 6), word)
        return support._vertical_up(distance, solid), support._step_cost1(distance, solid), flooded

    _assert_same(program, distance, solid)
    _assert_same(parcels.select_disjoint, solid)


def test_translation_matches_jax_on_integer_edges():
    signed = np.array([-128, -1, 0, 1, 127], np.int8)
    unsigned = np.array([0, 1, 127, 128, 255], np.uint8)

    def program(a, b):
        picked = jnp.where(a < 0, a, b.astype(jnp.int8))
        shifts = b << jnp.uint8(7), b >> jnp.uint8(1), jax.lax.clz(b)
        widened = a.astype(jnp.int32), b.astype(jnp.int32), a.astype(jnp.int32).astype(jnp.uint8)
        order = a < a[::-1], b < b[::-1], jnp.minimum(a, a[::-1]), jnp.maximum(b, b[::-1])
        return picked, shifts, widened, order, a + a, a * a, a - 1, b.sum(), b[jnp.array([3, 0])], ~b, (a > 0).any()

    _assert_same(program, signed, unsigned)


def test_translation_stops_at_an_unknown_operation():
    with pytest.raises(NotImplementedError, match="cumsum"):
        translate(jnp.cumsum, symbols("x", (4,), np.int32))


def test_translation_reports_a_lookup_that_can_leave_the_table():
    index = symbols("i", (1,), np.uint8)
    _, in_range = translate(lambda i: jnp.arange(4)[i], index)
    solver = z3.Solver()
    solver.add(z3.Not(z3.And(*in_range)))
    assert solver.check() == z3.sat
