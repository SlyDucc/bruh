"""Model vertical buoyancy alone as a column reference for ADR 0020."""

from dataclasses import fields

import flax.struct
import jax
import jax.numpy as jnp

from sim import native
from sim.cells import Cells
from sim.chemistry import Chemistry
from sim.fluids.parcels import GRAVITY_M_S2 as GRAVITY_M_S2
from sim.fluids.parcels import REST_M_S as REST_M_S
from sim.fluids.parcels import exchange_pairs as exchange_pairs
from sim.fluids.parcels import fluid_density as fluid_density
from sim.fluids.parcels import select_disjoint as select_disjoint


@flax.struct.dataclass
class ColumnFlow:
    """Gauge pressure at cell bottoms and motion from y to y+1 on each interior face.

    Velocity is in m/s and displacement in cell widths. Negative values point down.
    """

    pressure_pa: jax.Array
    velocity_m_s: jax.Array
    displacement: jax.Array


def _column(op, cells, chem, key, flow):
    if type(cells) is Cells:
        return native.direct(op, cells, chem, key, 0, column=flow)
    grid = Cells(**{field.name: getattr(cells, field.name) for field in fields(Cells)})
    result, history = native.direct(op, grid, chem, key, 0, column=flow)
    return cells.replace(**vars(result)), history


def initial_column_flow(cells: Cells, chem: Chemistry) -> ColumnFlow:
    """Start a column experiment at rest or rebuild it after external edits."""
    key = jax.random.key(0)
    if not native.enabled(cells, chem, key):
        history = native.reference_function("fluids.column", "initial_column_flow")(cells, chem)
        return ColumnFlow(**vars(history))
    pressure = jnp.zeros_like(cells.material, jnp.float32)
    rest = jnp.zeros_like(pressure[:, 1:])
    return _column(native.Operation.INIT_COLUMN, cells, chem, key, ColumnFlow(pressure, rest, rest))[1]


def column_flow_pass(cells: Cells, chem: Chemistry, flow: ColumnFlow) -> tuple[Cells, ColumnFlow]:
    """Advance vertical buoyancy alone, without powder slides or lateral transport.

    This column prototype carries motion only while denser fluid lies above lighter fluid.
    Once the pair is stable, it clears velocity and pending displacement immediately.
    It also resets faces touching an exchanged parcel. Gradual deceleration after
    stabilization remains part of the full ADR 0020 model.
    """
    key = jax.random.key(0)
    if not native.enabled(cells, chem, key):
        moved, history = native.reference_function("fluids.column", "column_flow_pass")(cells, chem, flow)
        return moved, ColumnFlow(**vars(history))
    return _column(native.Operation.COLUMN, cells, chem, key, flow)
