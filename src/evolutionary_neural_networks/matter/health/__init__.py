"""Pure health metrics and cycle detectors for the material world (ADR 0012, section 11).

Every mask is derived from `Chemistry` fields alone, so the same code works for any catalog. `Chemistry` is an
ordinary pytree argument, never a static one, so a caller can sweep compiled catalogs under one compiled function.
Loops over ticks and windows use `jax.lax.scan` with `unroll=1`.

Cycle detection reads one tick transition at a time. A transition can move matter to a neighboring cell in the
same tick, so each count takes the larger of a direct same-cell change and the net change of the relevant material
group over the interior. That keeps a cycle step visible even when the product cell is not the source cell.

The implementations live in the `metrics`, `cycles`, and `reports` submodules. This module only re-exports their
public surface, so imports from `matter.health` keep working.
"""

from .cycles import CycleCounts, cycles_complete, detect_tick_cycles
from .metrics import (
    HealthMasks,
    activity_fraction,
    build_health_masks,
    check_move_conservation,
    delete_edible,
    edible_count,
    material_counts,
)
from .reports import HealthReport, RecoveryReport, measure_health, measure_recovery

__all__ = [
    "CycleCounts",
    "HealthMasks",
    "HealthReport",
    "RecoveryReport",
    "activity_fraction",
    "build_health_masks",
    "check_move_conservation",
    "cycles_complete",
    "delete_edible",
    "detect_tick_cycles",
    "edible_count",
    "material_counts",
    "measure_health",
    "measure_recovery",
]
