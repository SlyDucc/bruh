"""The life pass: one tick of light, age, and emit writes."""

import jax
import jax.numpy as jnp

from ...cells import Cells, clamp_moisture
from ...chemistry import Chemistry
from .aging import advance_age
from .emit import apply_emits
from .light import column_light


def life_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with fresh light, advanced age, and emit writes.

    The key splits into one key per emit slot, and each slot key
    splits into a chance draw and an any-direction choice draw.
    The phase is unused, because no life rule is block based.

    Each slot first encodes every source cell with one int8 code
    for the batch it belongs to (0 up, 1 down, 2 to 7 any in face
    order, 8 self, -1 ineligible). The codes and products are
    padded once per slot. Each target then pulls the source one
    step against the emit offset, so a source emitting to
    `p + offset` lands at `p + offset`. Batches run in code order
    and the first hit per cell wins, which matches applying one
    write batch at a time in the same order.
    """
    light = column_light(cells.material, chem)
    snapshot, age = advance_age(cells.material, cells.age, chem)
    cur_material, cur_age, cur_burn, cur_moisture = apply_emits(cells, chem, key, snapshot, age, light)
    new_mat = cur_material.astype(jnp.uint8)
    return cells.replace(
        material=new_mat,
        age=cur_age,
        burn=cur_burn,
        light=light,
        moisture=clamp_moisture(cur_moisture, new_mat, chem),
    )
