"""Charge pass: diffusion through conductors (ADR 0012, sections 2, 3, and 5).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. It reads only the
`conducts` and `charged_into` chemistry arrays and the cell fields.

Charge diffuses in float as `charge + coeff` times the sum of
`neighbor charge - charge` over the six face neighbors whose
material conducts. The per-tick coefficient is
`minimum(CHARGE_RATE_PER_S * chem.tick_s, 0.5)`, so at the default
tick of 0.05 seconds it is 0.15, as before. The cap keeps the update
stable even at large ticks. A cell whose own
material does not conduct keeps its charge. Charge is trapped in
non-conductors: they neither receive nor give charge, because a
conducting neighbor counts only conducting neighbors. Edge
neighbors replicate the border cell, so a border cell does not
drain into a phantom zero-charge outside.

The diffused charge is rounded and clipped to [-127, 127] and
stored as int8. A cell whose stored charge is then nonzero and
whose material has `charged_into` set becomes `charged_into` with
charge 0. The threshold is exactly nonzero stored charge. The key
and the block phase are unused, because diffusion is deterministic.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells
from ..chemistry import Chemistry

CHARGE_RATE_PER_S = 3.0
_CHARGE_MIN = -127
_CHARGE_MAX = 127


def _conducting_delta(charge_f: jax.Array, conducts: jax.Array) -> jax.Array:
    """Return the sum of charge gaps over conducting face neighbors."""
    padded_charge = jnp.pad(charge_f, 1, mode="edge")
    padded_conducts = jnp.pad(conducts, 1, mode="edge")
    neighbor_charge = (
        padded_charge[2:, 1:-1, 1:-1],
        padded_charge[:-2, 1:-1, 1:-1],
        padded_charge[1:-1, 2:, 1:-1],
        padded_charge[1:-1, :-2, 1:-1],
        padded_charge[1:-1, 1:-1, 2:],
        padded_charge[1:-1, 1:-1, :-2],
    )
    neighbor_conducts = (
        padded_conducts[2:, 1:-1, 1:-1],
        padded_conducts[:-2, 1:-1, 1:-1],
        padded_conducts[1:-1, 2:, 1:-1],
        padded_conducts[1:-1, :-2, 1:-1],
        padded_conducts[1:-1, 1:-1, 2:],
        padded_conducts[1:-1, 1:-1, :-2],
    )
    delta = jnp.zeros_like(charge_f)
    for neigh_charge, neigh_conducts in zip(neighbor_charge, neighbor_conducts, strict=True):
        delta = delta + jnp.where(neigh_conducts, neigh_charge - charge_f, 0.0)
    return delta


def charge_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with diffused charge and charged transforms applied.

    The key and the phase are unused, because diffusion and the
    charged transform are deterministic.
    """
    charge_f = cells.charge.astype(jnp.float32)
    conducts = chem.conducts[cells.material]
    coeff = jnp.minimum(jnp.float32(CHARGE_RATE_PER_S) * chem.tick_s, jnp.float32(0.5))
    diffused = jnp.where(conducts, charge_f + coeff * _conducting_delta(charge_f, conducts), charge_f)
    charge_new = jnp.clip(jnp.rint(diffused), _CHARGE_MIN, _CHARGE_MAX).astype(jnp.int8)
    charged_into = chem.charged_into[cells.material]
    transform = (charge_new != 0) & (charged_into >= 0)
    new_material = jnp.where(transform, charged_into, cells.material.astype(jnp.int32)).astype(jnp.uint8)
    new_charge = jnp.where(transform, jnp.int8(0), charge_new).astype(jnp.int8)
    return cells.replace(material=new_material, charge=new_charge)
