"""Compute expected multiply-adds independently of the Sim binding and its replay metadata."""

import os

import jax
import jax.numpy as jnp
import numpy as np


def expect_fused():
    return jax.default_backend() == "cpu" and os.environ.get("SIM_CPU_ROUNDING") == "fused"


def archive_fuses():
    """Determine how the old JAX compiler rounds ordinary CPU arithmetic on this target."""
    if jax.default_backend() != "cpu":
        return False
    probe = jax.jit(lambda charge, delta: charge + jnp.float32(0.15) * delta)
    return float(probe(np.float32(1), np.float32(-10))) < -0.5


def multiply_add(a, b, c, *, fused):
    """Round a finite binary32 multiply-add independently of compiler contraction."""
    left, right, addend = (np.asarray(value, np.float32) for value in (a, b, c))
    if not fused:
        return left * right + addend

    # The product fits in binary64. TwoSum recovers what the addition lost at a binary32 midpoint.
    product = left.astype(np.float64) * right
    total = product + addend
    part = total - product
    error = (product - (total - part)) + (addend - part)
    # Round inexact sums to an odd low bit before narrowing (test_fused_oracle_preserves_small_addends_at_a_tie).
    adjust = (error != 0) & ((total.view(np.uint64) & 1) == 0)
    toward = np.copysign(np.float64(np.inf), error)
    return np.where(adjust, np.nextafter(total, toward), total).astype(np.float32)
