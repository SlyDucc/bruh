"""Check charge diffusion against independent face transfers with explicit rounding."""

import jax
import jax.numpy as jnp
import numpy as np
from _heat_oracle import heat_result

from sim import native
from sim.step import run_tick


def _charge_result(cells, chem, *, fused):
    """Add each conducting face once and apply equal and opposite deltas to its endpoints."""
    material = np.asarray(cells.material)
    conducts = np.asarray(chem.conducts, bool)[material]
    charge = np.asarray(cells.charge, np.float32)
    delta = np.zeros_like(charge)
    for axis in (-3, -2, -1):
        first = [slice(None)] * charge.ndim
        second = first.copy()
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(first), tuple(second)
        diff = np.where(conducts[a] & conducts[b], charge[b] - charge[a], 0)
        delta[a] += diff
        delta[b] -= diff

    factor = min(np.float32(3) * np.float32(chem.tick_s), np.float32(1 / 6))
    # A binary32 coefficient times a six-face integer delta fits exactly in binary64.
    transfer = delta.astype(np.float64 if fused else np.float32) * factor
    value = (charge + transfer).astype(np.float32)
    rounded = np.clip(np.rint(value), -127, 127).astype(np.int8)
    product = np.asarray(chem.charged_into)[material]
    change = (rounded != 0) & (product >= 0)
    return cells.replace(
        material=np.where(change, product, material).astype(np.uint8),
        charge=np.where(change, np.int8(0), rounded),
    ).clear_changed_sites(cells.material)


def _native_fuses():
    """Check ordinary CPU arithmetic independently of the binding's rounding flag."""
    if jax.default_backend() != "cpu":
        return False
    probe = jax.jit(lambda charge, delta: charge + jnp.float32(0.15) * delta)
    result = float(probe(np.float32(1), np.float32(-10)))
    return result < -0.5


def _archive_fuses(reference, cells, keys, ticks, chem):
    """Probe the compiled archive itself. AVX2 can blend the conductor mask between the multiply and add."""
    # Isolate two conductors. At -1 + 0.15f * 10 the rounded product gives 0.5, and fusion gives the next float.
    pair = (0, 1, 1, slice(1, 3))
    probe = cells.replace(
        material=cells.material.at[0].set(chem.names.index("rock")).at[pair].set(chem.names.index("chargedmetal")),
        temp=cells.temp.at[0].set(20),
        burn=cells.burn.at[0].set(0),
        charge=cells.charge.at[pair].set(jnp.array([-1, 9], jnp.int8)),
    )
    result = int(reference(probe, keys, ticks).charge[0, 1, 1, 1])
    assert result in (0, 1)
    return result == 1


def charge_expectations(chem, passes, reference, cells, keys, ticks):
    """Evaluate charge from each arithmetic mode's heat and fire results."""
    native_before = archived_before = cells
    if len(passes) > 1:
        with native.reference():
            prefix = jax.vmap(lambda c, k, t: run_tick(c, chem, k, t, passes=passes[:-1]))
            archived_before = jax.jit(prefix)(cells, keys, ticks)
        if jax.default_backend() == "cpu":
            native_before = archived_before
        else:
            native_before = heat_result(chem, passes[:-1], cells, keys, ticks)
    expected = _charge_result(native_before, chem, fused=_native_fuses())
    archive_fused = _archive_fuses(reference, cells, keys, ticks, chem)
    archive = _charge_result(archived_before, chem, fused=archive_fused)
    return expected, archive
