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
    """A binary64 product holds both binary32 significands before the final cast."""
    left = np.asarray(a, np.float32)
    product = left.astype(np.float64 if fused else np.float32) * np.asarray(b, np.float32)
    return (product + np.asarray(c, np.float32)).astype(np.float32)
