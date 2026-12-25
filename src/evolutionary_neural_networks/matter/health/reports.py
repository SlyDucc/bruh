"""Windowed health and recovery rollouts with their report records (ADR 0012, section 11)."""

import flax.struct
import jax
import jax.numpy as jnp
from matter_physics.cells import Cells
from matter_physics.chemistry import Chemistry
from matter_physics.step import DEFAULT_PASS_RATES, run_tick

from .cycles import CycleCounts, _zero_counts, detect_tick_cycles
from .metrics import activity_fraction, build_health_masks, delete_edible, edible_count, material_counts


@flax.struct.dataclass
class HealthReport:
    """Windowed health measurements from one rollout.

    `activity_per_window` and `edible_per_window` hold one entry per
    window. `cycles` holds the accumulated event totals, and
    `final_counts` and `final_cells` describe the last tick.
    """

    activity_per_window: jax.Array
    edible_per_window: jax.Array
    cycles: CycleCounts
    final_counts: jax.Array
    final_cells: Cells


def measure_health(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    n_windows: int,
    window_ticks: int = 100,
    rates: tuple[int, ...] | None = DEFAULT_PASS_RATES,
) -> HealthReport:
    """Run a windowed rollout and collect activity, food, and cycle counts.

    Tick phase continues across windows: one tick counter starts at 0
    and increments once per tick, so a window boundary never resets
    it. Each tick folds its transition into the cycle total through
    `detect_tick_cycles`, with the burnout flag carried across ticks
    and windows.
    """
    masks = build_health_masks(chem)

    def tick_body(carry, _offset):
        cur, tick, counts, seen = carry
        nxt = run_tick(cur, chem, key, tick, rates=rates)
        counts, seen = detect_tick_cycles(cur, nxt, chem, masks, counts, seen)
        return (nxt, tick + 1, counts, seen), None

    def window_body(carry, _index):
        start_material = carry[0].material
        (cur, tick, counts, seen), _ = jax.lax.scan(
            tick_body, carry, jnp.arange(window_ticks, dtype=jnp.int32), unroll=1
        )
        out = (activity_fraction(start_material, cur.material), edible_count(cur.material, masks))
        return (cur, tick, counts, seen), out

    init = (cells, jnp.zeros((), jnp.int32), _zero_counts(), jnp.asarray(False))
    (final_cells, _tick, counts, _seen), (activity, edible) = jax.lax.scan(
        window_body, init, jnp.arange(n_windows, dtype=jnp.int32), unroll=1
    )
    return HealthReport(
        activity_per_window=activity,
        edible_per_window=edible,
        cycles=counts,
        final_counts=material_counts(final_cells.material, len(chem.names)),
        final_cells=final_cells,
    )


@flax.struct.dataclass
class RecoveryReport:
    """Edible recovery after deleting every edible cell.

    `edible_start` counts edible interior cells before deletion,
    `edible_after_delete` counts them right after (zero by
    construction), and `edible_final` counts them at the end of the
    rollout. `recovery_ratio` is the final count over the larger of
    the start count and 1.
    """

    edible_start: jax.Array
    edible_after_delete: jax.Array
    edible_final: jax.Array
    recovery_ratio: jax.Array
    edible_per_window: jax.Array


def measure_recovery(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    n_windows: int,
    window_ticks: int = 100,
    rates: tuple[int, ...] | None = DEFAULT_PASS_RATES,
) -> RecoveryReport:
    """Delete all edible cells, roll out, and measure how food returns."""
    masks = build_health_masks(chem)
    edible_start = edible_count(cells.material, masks)
    cleared = delete_edible(cells, chem, masks)
    edible_after_delete = edible_count(cleared.material, masks)
    health = measure_health(cleared, chem, key, n_windows, window_ticks, rates)
    edible_final = edible_count(health.final_cells.material, masks)
    ratio = edible_final.astype(jnp.float32) / jnp.maximum(edible_start.astype(jnp.float32), 1.0)
    return RecoveryReport(
        edible_start=edible_start,
        edible_after_delete=edible_after_delete,
        edible_final=edible_final,
        recovery_ratio=ratio.astype(jnp.float32),
        edible_per_window=health.edible_per_window,
    )
