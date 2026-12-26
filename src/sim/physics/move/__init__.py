"""Apply native block movement and select active blocks for sparse batches."""

import jax
import jax.numpy as jnp

from sim import native
from sim.cells import (
    Cells,
    block_offset,
    to_corners,
)
from sim.cells import block_valid_axes as block_valid_axes
from sim.cells import effective_density as effective_density
from sim.cells import from_corners as from_corners
from sim.chemistry import Chemistry
from sim.schema.base import GAS, SOLID

__all__ = ["DROP_REACH", "idle_move_blocks", "move_pass", "sparse_move_batch"]


# How many cells away a liquid can find a drop. A film wider than this keeps its middle (ADR 0036).
DROP_REACH = 8
_BLOCKED = 255


def downhill_weights(cells: Cells, chem: Chemistry) -> jax.Array:
    """Rank the materials once for both downhill implementations."""
    # One byte per cell keeps this search cheap: gases weigh nothing next to a liquid, and solids never give way.
    order = 1 + jnp.sum(chem.density[:, None] > chem.density, axis=1)
    rank = jnp.where(chem.state == GAS, 0, jnp.where(chem.state == SOLID, _BLOCKED, order)).astype(jnp.uint8)
    return rank[cells.material]


def movement_draws(key, block_shape):
    """Keep both movement backends on the same random stream."""
    mirror_key, sideways_key = jax.random.split(key, 2)
    mirror_bit = jax.random.uniform(mirror_key, block_shape) < 0.5
    return mirror_bit, jax.random.uniform(sideways_key, (8, *block_shape))


def move_pass(
    cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array, *, powders_only=False, blocked=None
) -> Cells:
    """Exchange payloads while preserving site fields and the caller's block phase."""
    if not native.enabled(cells, chem, key):
        move = native.reference_function("physics.move", "move_pass")
        return move(cells, chem, key, phase, powders_only=powders_only, blocked=blocked)
    op = native.Operation.POWDER if powders_only else native.Operation.MOVE
    return native.direct(op, cells, chem, key, phase, reserved=blocked)


def exchange_payload(cells: Cells, sources: jax.Array) -> Cells:
    """Transport material and payload while leaving the site fields in place."""

    def exchange(field):
        return field.ravel()[sources]

    return cells.replace(
        material=exchange(cells.material),
        temp=exchange(cells.temp),
        charge=exchange(cells.charge),
        burn=exchange(cells.burn),
        age=exchange(cells.age),
        moisture=None if cells.moisture is None else exchange(cells.moisture),
    )


def idle_move_blocks(cells: Cells, chem: Chemistry, phase: int | jax.Array) -> jax.Array:
    """Prove a subset of blocks idle for this offset only (test_move_activity.py).

    Solids cannot exchange. If every other corner has the same material and
    effective density, neither gravity nor spreading can initiate a swap.
    Equal gas temperatures are sufficient to rule out buoyancy. Other
    materials do not use temperature for movement.
    """
    offset = block_offset(phase)
    material = jnp.stack(to_corners(cells.material, offset))
    mobile = chem.state[material] != SOLID
    first = jnp.max(jnp.where(mobile, material, 0), axis=0)
    same = jnp.all(~mobile | (material == first), axis=0)
    temp = jnp.stack(to_corners(cells.temp, offset))
    low = jnp.min(jnp.where(mobile, temp, jnp.inf), axis=0)
    high = jnp.max(jnp.where(mobile, temp, -jnp.inf), axis=0)
    return same & ((chem.state[first] != GAS) | (low == high) | ~jnp.any(mobile, axis=0))


def sparse_move_batch(cells: Cells, chem: Chemistry, keys: jax.Array, phase, capacity: int, *, skip_idle=False):
    """Run a fixed-capacity movement pass for a batch of worlds.

    Close over capacity and skip_idle under jit. The flag reports full-grid fallback on overflow
    or differing phases (test_sparse_move.py). The optional idle check bypasses padded work.
    """
    if capacity < 1:
        raise ValueError("capacity must be positive")
    if native._reference.get():
        sparse = native.reference_function("physics.move", "sparse_move_batch")
        return sparse(cells, chem, keys, phase, capacity, skip_idle=skip_idle)
    phases = jnp.broadcast_to(phase, (cells.material.shape[0],))
    phase = phases[0]
    active = ~jax.vmap(idle_move_blocks, in_axes=(0, None, None))(cells, chem, phase)
    count = active.sum()
    fallback = (count > capacity) | jnp.any(phases != phase)

    def full():
        return jax.vmap(move_pass, in_axes=(0, None, 0, 0))(cells, chem, keys, phases)

    def selected():
        def move(c, k, mask):
            return native.direct(native.Operation.MOVE, c, chem, k, phase, active_blocks=mask)

        return jax.vmap(move)(cells, keys, active)

    def check_idle():
        return jax.lax.cond(count == 0, lambda: cells, selected)

    result = jax.lax.cond(fallback, full, check_idle if skip_idle else selected)
    return result, fallback
