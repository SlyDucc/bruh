"""Charge pass: diffusion through conductors (ADR 0012, sections 2, 3, and 5).

- Charge diffuses in float as `charge + coeff * sum(neighbor charge - charge)` over the six face neighbors whose
  material conducts. A non-conductor keeps its charge: it neither receives nor gives charge.
- The coefficient per tick is `minimum(CHARGE_RATE_PER_S * chem.tick_s, MAX_CHARGE_COEFF)`, which is 0.15 at the
  default tick of 0.05 seconds. The 1/6 cap keeps the 6-neighbor explicit Laplacian a convex combination at large
  ticks (`test_charge_large_tick_stays_bounded_and_non_oscillatory`).
- Edge neighbors replicate the border cell, so a border cell does not drain into a zero-charge outside.
- The result is rounded, clipped to [-127, 127], and stored as int8. A cell whose stored charge is then nonzero and
  whose material has `charged_into` set becomes `charged_into` with charge 0.
- The key and the block phase are unused, because diffusion is deterministic.
"""

import jax
import jax.numpy as jnp

from ..cells import FACE_NEIGHBOR_SLICES, Cells
from ..chemistry import Chemistry

CHARGE_RATE_PER_S = 3.0
# 6-neighbor explicit Laplacian convex-combination bound (test_charge_large_tick_stays_bounded_and_non_oscillatory).
MAX_CHARGE_COEFF = 1.0 / 6.0
_CHARGE_MIN = -127
_CHARGE_MAX = 127


def _conducting_delta(charge_f: jax.Array, conducts: jax.Array) -> jax.Array:
    """Return the sum of charge gaps over conducting face neighbors."""
    padded_charge = jnp.pad(charge_f, 1, mode="edge")
    padded_conducts = jnp.pad(conducts, 1, mode="edge")
    delta = jnp.zeros_like(charge_f)
    for neighbor in FACE_NEIGHBOR_SLICES:
        delta = delta + jnp.where(padded_conducts[neighbor], padded_charge[neighbor] - charge_f, 0.0)
    return delta


def _coefficient(chem: Chemistry) -> jax.Array:
    return jnp.minimum(jnp.float32(CHARGE_RATE_PER_S) * chem.tick_s, jnp.float32(MAX_CHARGE_COEFF))


def charge_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Return new cells with diffused charge and charged transforms applied.

    The key and the phase are unused, because diffusion and the
    charged transform are deterministic.
    """
    charge_f = cells.charge.astype(jnp.float32)
    conducts = chem.conducts[cells.material]
    coeff = _coefficient(chem)
    diffused = jnp.where(conducts, charge_f + coeff * _conducting_delta(charge_f, conducts), charge_f)
    charge_new = jnp.clip(jnp.rint(diffused), _CHARGE_MIN, _CHARGE_MAX).astype(jnp.int8)
    charged_into = chem.charged_into[cells.material]
    transform = (charge_new != 0) & (charged_into >= 0)
    new_material = jnp.where(transform, charged_into, cells.material.astype(jnp.int32)).astype(jnp.uint8)
    new_charge = jnp.where(transform, jnp.int8(0), charge_new).astype(jnp.int8)
    return cells.replace(material=new_material, charge=new_charge)


def cuda_charge_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Diffuse charge and apply catalog transformations on the same CUDA stream as the surrounding JAX passes."""
    outputs = (jax.ShapeDtypeStruct.like(cells.material), jax.ShapeDtypeStruct.like(cells.charge))
    call = jax.ffi.ffi_call("enn_charge", outputs, vmap_method="broadcast_all")
    material, charge = call(cells.material, cells.charge, chem.conducts, chem.charged_into, _coefficient(chem))
    return cells.replace(material=material, charge=charge)
