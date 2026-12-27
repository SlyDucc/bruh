"""Check heat conduction with independent material shares and explicit face transfer rounding."""

import jax
import jax.numpy as jnp
import numpy as np
from _rounding_oracle import archive_fuses, expect_fused, multiply_add

from sim import native
from sim.cells import FACE_NEIGHBOR_SLICES
from sim.step import run_tick


def _shares(chem, xp):
    """Compute the default catalog's directed shares with binary32 or archived device division."""
    capacity = xp.asarray(chem.density, xp.float32) * xp.asarray(chem.heat_capacity, xp.float32)
    conductivity = xp.asarray(chem.diffusivity, xp.float32) * capacity
    a, b = conductivity[:, None], conductivity[None, :]
    pair = 2 * a * b / (a + b)
    size = xp.float32(chem.cell_size_m)
    factor = xp.float32(chem.heat_speedup) * xp.float32(chem.tick_s) / (size * size)
    limit = xp.minimum(capacity[:, None], capacity[None, :]) / 8
    return np.asarray(xp.minimum(pair * factor, limit) / capacity[:, None])


def heat_result(chem, passes, cells, keys, ticks, *, archived=False):
    """Apply the six transfers on the host, then replay phase changes, stochastic rounding and optional fire."""
    # XLA GPU division can put a capped share one float below 1/8 and change the bfloat16 draw.
    shares = _shares(chem, jnp if archived else np)
    fused = archive_fuses() if archived else expect_fused()
    material = np.asarray(cells.material)
    temp = np.asarray(cells.temp, np.float32)
    pad = ((0, 0), (1, 1), (1, 1), (1, 1))
    materials = np.pad(material, pad, mode="edge")
    temperatures = np.pad(temp, pad, mode="edge")
    delta = np.zeros_like(temp)
    for face in FACE_NEIGHBOR_SLICES:
        neighbor = (slice(None), *face)
        delta = multiply_add(shares[material, materials[neighbor]], temperatures[neighbor] - temp, delta, fused=fused)

    finish = native.reference_function("physics.heat", "_finish_heat")

    def replay(c, key, tick, diffused):
        def heat(state, catalog, draw, phase):
            return finish(state, catalog, draw, diffused)

        return run_tick(c, chem, key, tick, passes=(heat, *passes[1:]))

    with native.reference():
        return jax.jit(jax.vmap(replay))(cells, keys, ticks, temp + delta)
