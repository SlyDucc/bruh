"""Python side of `rust/src/sight.rs`: the grid part of `senses.sense_all` for the CPU (ADR 0037).

A bfloat16 has 65,536 bit patterns, so JAX computes its tanh values once for all of them, and Rust reads that table.
Both engines then use the same tanh.
"""

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from ..cells import Cells
from ..native import call_library
from .bodies import Bodies
from .los import _build_los_tables
from .rays import _ray_offsets_np

_VIEW_CELLS = 54
_CHANNELS = 10


@cache
def _tables(ray_range: int) -> tuple[np.ndarray, ...]:
    """Return the tables that no world changes, in the order that `matter_sense` reads."""
    with jax.ensure_compile_time_eval():
        values = jax.lax.bitcast_convert_type(jnp.arange(1 << 16, dtype=jnp.uint16), jnp.bfloat16).astype(jnp.float32)
        temp = np.asarray(jnp.tanh((values - 20.0) * jnp.float32(0.01)))
        tanh = np.asarray(jnp.tanh(values))
    return (temp, tanh, *(table.ravel() for table in _build_los_tables()), *_ray_offsets_np(ray_range))


def native_sight(
    cells: Cells, bodies: Bodies, features: jax.Array, transparent: jax.Array, empty: jax.Array, ray_range: int
) -> list[jax.Array]:
    """Return the `(A, 54, 10)` view and the `(A, 10)` aimed cell of each body, as `senses.sense_all`.

    `features` holds the `(materials, 5)` table of `senses._mat_table`. A `ray_range` above 0 replaces the far cells by
    rays of that length.
    """
    count = int(bodies.pos.shape[0])
    outputs = [
        jax.ShapeDtypeStruct((count, _VIEW_CELLS, _CHANNELS), jnp.float32),
        jax.ShapeDtypeStruct((count, _CHANNELS), jnp.float32),
    ]
    return call_library(
        "matter_sense",
        outputs,
        cells.material,
        cells.temp,
        cells.light,
        cells.odor,
        cells.sound,
        # Rust reads a field with zero cells as a field that the world does not have.
        jnp.zeros((0, 0, 0), jnp.uint8) if cells.moisture is None else cells.moisture,
        features,
        bodies.pos,
        bodies.facing,
        bodies.alive,
        transparent,
        empty,
        *_tables(ray_range),
    )
