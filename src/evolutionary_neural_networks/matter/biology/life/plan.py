"""Plan of the emit work that the chemistry tables allow.

`emit_plan` skips slots, direction batches, and need scans that the emit tables rule out. The skipped work cannot
write, and every slot keeps its own key, so the result is the same as running every slot.
"""

from typing import NamedTuple

import jax
from jax.core import Tracer

from ...chemistry import Chemistry
from ...schema.base import ANY, DOWN, E_MAX, SELF, UP

_ALL_DIRS = frozenset((UP, DOWN, ANY, SELF))


class SlotPlan(NamedTuple):
    """The work one emit slot can need: index, directions, and active gates."""

    slot: int
    dirs: frozenset[int]
    has_need: bool
    has_need_below: bool
    has_min_light: bool
    has_need_moisture_below: bool
    has_consume_moisture_below: bool


def full_plan() -> tuple[SlotPlan, ...]:
    """Return the plan that runs every slot, every direction, and all gates."""
    return tuple(SlotPlan(slot, _ALL_DIRS, True, True, True, True, True) for slot in range(E_MAX))


def emit_plan(chem: Chemistry) -> tuple[SlotPlan, ...]:
    """Return one `SlotPlan` for each slot that can write.

    A row can fire only when its product is set and its chance is
    above 0, because the chance draw lies in [0, 1) and the compare
    is strict. Directions and needs are read from those rows only.
    The plan is read from the tables of this call, so a `chem.replace`
    variant gets its own plan. Traced tables give the full plan.
    `tests/python/matter/biology/test_life_emit_plan.py` compares the
    two plans bit for bit.
    """
    tables = (
        chem.emit_product,
        chem.emit_dir,
        chem.emit_chance,
        chem.emit_need,
        chem.emit_need_below,
        chem.emit_min_light,
        chem.emit_need_moisture_below,
        chem.emit_consume_moisture_below,
    )
    if any(isinstance(table, Tracer) for table in tables):
        return full_plan()
    product, direction, chance, need, need_below, min_light, need_m, consume_m = jax.device_get(tables)
    live = (product >= 0) & (chance > 0)
    return tuple(
        SlotPlan(
            slot,
            frozenset(direction[live[:, slot], slot].tolist()),
            bool((need[live[:, slot], slot] >= 0).any()),
            bool((need_below[live[:, slot], slot] >= 0).any()),
            bool((min_light[live[:, slot], slot] > 0).any()),
            bool((need_m[live[:, slot], slot] > 0).any()),
            bool((consume_m[live[:, slot], slot] > 0).any()),
        )
        for slot in range(E_MAX)
        if live[:, slot].any()
    )
