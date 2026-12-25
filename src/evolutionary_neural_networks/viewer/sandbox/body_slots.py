"""Fits agent bodies to the sandbox's fixed slots: slot count, inventory size, and a fresh body in one slot."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig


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


def place_body(bodies: Bodies, slot: int, pos: tuple[int, int, int], facing: int, cfg: BodyConfig) -> Bodies:
    """Put a newborn body with an empty inventory in `slot`, so that nothing of the last occupant stays."""
    arrays = {
        name: np.array(value) for name in Bodies.__dataclass_fields__ if (value := getattr(bodies, name)) is not None
    }
    arrays["pos"][slot] = pos
    arrays["facing"][slot] = facing
    arrays["alive"][slot] = True
    arrays["energy"][slot] = cfg.initial_energy
    arrays["health"][slot] = cfg.max_health
    arrays["oxygen"][slot] = 1.0
    arrays["body_temp"][slot] = cfg.initial_temp
    for name in ("grounded", "inv_mat", "inv_temp", "inv_age", "inv_burn", "inv_has", "inv_moisture", "signal"):
        if name in arrays:
            arrays[name][slot] = 0
    return bodies.replace(**{name: jnp.asarray(value, dtype=value.dtype) for name, value in arrays.items()})
