"""Standalone growth and spread from an aged material snapshot."""

import jax
import jax.numpy as jnp

from sim import native
from sim.biology.life.plan import SlotPlan as SlotPlan
from sim.biology.life.plan import emit_plan as emit_plan
from sim.cells import Cells
from sim.chemistry import Chemistry
from sim.schema.base import ANY as ANY
from sim.schema.base import DOWN as DOWN
from sim.schema.base import E_MAX as E_MAX
from sim.schema.base import SELF as SELF
from sim.schema.base import UP as UP


def apply_emits(cells: Cells, chem: Chemistry, key: jax.Array, snapshot, age, light):
    """Return material IDs, age, burn and drained moisture before the final capacity clamp."""
    state = cells.replace(material=snapshot.astype(jnp.uint8), age=age, light=light)
    if not native.enabled(state, chem, key):
        return native.reference_function("biology.life.emit", "apply_emits")(cells, chem, key, snapshot, age, light)
    out = native.direct(native.Operation.EMIT, state, chem, key, 0)
    return out.material.astype(jnp.int32), out.age, out.burn, out.moisture
