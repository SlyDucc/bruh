"""Replay the grid draws against `jax.random` on the test device."""

import re
from collections import Counter

import jax
import numpy as np
import pytest

from evolutionary_neural_networks.matter import draws

SHAPES = [(1,), (5,), (3, 5, 7), (16, 8, 16, 4), (32, 16, 32)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("make_key", [jax.random.PRNGKey, jax.random.key])
def test_draws_equal_jax_random(shape, make_key):
    key = jax.random.fold_in(make_key(7), 3)
    np.testing.assert_array_equal(draws.uniform(key, shape), jax.random.uniform(key, shape))
    np.testing.assert_array_equal(draws.randint(key, shape, 0, 6), jax.random.randint(key, shape, 0, 6))


def test_batched_draws_equal_jax_random():
    """Training draws for many worlds inside one compiled call."""
    keys = jax.random.split(jax.random.PRNGKey(1), 4)
    shape = (4, 6, 8)

    def batch(draw):
        return jax.jit(jax.vmap(draw))(keys)

    np.testing.assert_array_equal(
        batch(lambda key: draws.uniform(key, shape)), batch(lambda key: jax.random.uniform(key, shape))
    )
    np.testing.assert_array_equal(
        batch(lambda key: draws.randint(key, shape, 0, 6)), batch(lambda key: jax.random.randint(key, shape, 0, 6))
    )


def test_draws_reject_a_key_of_another_generator():
    with pytest.raises(TypeError, match="shape"):
        draws.uniform(jax.random.key(0, impl="rbg"), (4,))


def test_draws_reject_other_bit_widths():
    with pytest.raises(NotImplementedError, match="16"):
        draws._random_bits(jax.random.PRNGKey(0), 16, (4,))


def _operations(draw, platform: str) -> Counter:
    """Count the operations that JAX emits for a platform. The platform itself does not need to be present."""
    lowered = jax.jit(draw).trace(jax.random.PRNGKey(0)).lower(lowering_platforms=(platform,))
    return Counter(re.findall(r"stablehlo\.(\w+)", lowered.as_text()))


@pytest.mark.parametrize("name, limits", [("uniform", ()), ("randint", (0, 6))])
def test_gpu_draws_keep_the_jax_generator(name, limits):
    def count(module):
        return _operations(lambda key: getattr(module, name)(key, (4, 6, 8), *limits), "cuda")

    ours, reference = count(draws), count(jax.random)
    del ours["constant"], reference["constant"]  # Choosing the platform can leave an unused constant behind.
    assert ours["xor"] > 0
    assert ours == reference


def test_cpu_draws_run_without_a_loop_and_are_stored_once():
    operations = _operations(lambda key: draws.uniform(key, (4, 6, 8)), "cpu")
    assert operations["while"] == 0
    assert operations["optimization_barrier"] == 1
