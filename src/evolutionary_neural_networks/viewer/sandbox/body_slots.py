"""Fits agent bodies to the sandbox's fixed slot count and inventory size."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import Bodies


def _widen_inventory(bodies: Bodies, size: int) -> Bodies:
    """Append empty inventory slots up to `size`. A wider inventory stays as it is."""
    extra = size - int(bodies.inv_has.shape[1])
    if extra <= 0:
        return bodies
    names = ("inv_mat", "inv_temp", "inv_age", "inv_burn", "inv_moisture", "inv_has")
    fields = {name: getattr(bodies, name) for name in names if getattr(bodies, name) is not None}
    return bodies.replace(**{name: jnp.pad(values, ((0, 0), (0, extra))) for name, values in fields.items()})


def resize_bodies(bodies: Bodies, count: int, inventory_size: int) -> Bodies:
    """Pad with dead slots or truncate `bodies` to `count` slots, each with at least `inventory_size` item slots."""
    bodies = _widen_inventory(bodies, inventory_size)
    current = int(np.asarray(bodies.pos).shape[0])
    if current == count:
        return bodies

    def fix(arr):
        values = np.asarray(arr)
        if current < count:
            pad = [(0, count - current)] + [(0, 0)] * (values.ndim - 1)
            values = np.pad(values, pad)
        else:
            values = values[:count]
        return jnp.asarray(values, dtype=values.dtype)

    fields: dict[str, Any] = {
        name: None if getattr(bodies, name) is None else fix(getattr(bodies, name))
        for name in Bodies.__dataclass_fields__
    }
    return Bodies(**fields)
