"""Random draws for whole grids: the same numbers as `jax.random`, computed faster on CPU.

JAX compiles the rounds of its Threefry generator as a loop on CPU, and the loop stores the whole grid after each
group of four rounds. This module writes the rounds out, so that XLA computes each draw in one pass over the grid.
Other devices keep the JAX generator, which has no such loop there.

Every draw is bit for bit the draw of `jax.random` for the same key (proof: tests/python/proofs/test_draw_proofs.py,
replay: tests/python/matter/test_draws.py).
"""

import math

import jax
import jax.numpy as jnp
from jax.extend.random import define_prng_impl

# Threefry-2x32 with 20 rounds: https://www.thesalmons.org/john/random123/papers/random123sc11.pdf
_ROTATIONS = ((13, 15, 26, 6), (17, 29, 16, 24))
_KEY_PARITY = 0x1BD11BDA


def threefry(key_0: jax.Array, key_1: jax.Array, x: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return the two random words of each counter `(x, y)`. Every argument is uint32."""
    schedule = (key_0, key_1, key_0 ^ key_1 ^ jnp.uint32(_KEY_PARITY))
    x, y = x + key_0, y + key_1
    for group in range(5):
        for rotation in _ROTATIONS[group % 2]:
            x = x + y
            y = ((y << jnp.uint32(rotation)) | (y >> jnp.uint32(32 - rotation))) ^ x
        x = x + schedule[(group + 1) % 3]
        y = y + schedule[(group + 2) % 3] + jnp.uint32(group + 1)
    return x, y


def _unrolled_bits(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Draw 32 bits for each element from the counter that `jax.random.bits` gives it."""
    index = jnp.arange(math.prod(shape), dtype=jnp.uint32).reshape(shape)
    x, y = threefry(key[0], key[1], jnp.uint32(0), index)
    # Without the barrier, XLA CPU repeats the generator inside every reader of the draws.
    return jax.lax.optimization_barrier(x ^ y)


def _random_bits(key: jax.Array, bit_width: int, shape: tuple[int, ...]) -> jax.Array:
    if bit_width != 32:
        raise NotImplementedError(f"grid draws use 32 bits, not {bit_width}")
    return jax.lax.platform_dependent(
        key,
        cpu=lambda raw: _unrolled_bits(raw, shape),
        default=lambda raw: jax.random.bits(raw, shape, jnp.uint32),
    )


# JAX turns the bits into floats and integers itself, so only the generator is replaced here.
_UNROLLED = define_prng_impl(
    key_shape=(2,),
    seed=jax.random.PRNGKey,
    split=jax.random.split,
    random_bits=_random_bits,
    fold_in=jax.random.fold_in,
    name="unrolled_threefry2x32",
)


def _unrolled(key: jax.Array) -> jax.Array:
    """Return the same Threefry key with the unrolled generator, from a `jax.random.PRNGKey` or `jax.random.key`."""
    data = jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key
    return jax.random.wrap_key_data(data, impl=_UNROLLED)


def uniform(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Return `jax.random.uniform(key, shape)` for a Threefry key."""
    return jax.random.uniform(_unrolled(key), shape)


def randint(key: jax.Array, shape: tuple[int, ...], low: int, high: int) -> jax.Array:
    """Return `jax.random.randint(key, shape, low, high)` for a Threefry key."""
    return jax.random.randint(_unrolled(key), shape, low, high)
