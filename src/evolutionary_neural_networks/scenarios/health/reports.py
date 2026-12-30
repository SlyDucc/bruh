"""Windowed health and recovery rollouts with their report records (ADR 0012, section 11)."""

import torch
from torch import Tensor

from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, run_tick, run_ticks
from evolutionary_neural_networks.tensors import TensorRecord, tensor_record

from .cycles import CycleCounts, _zero_counts, detect_tick_cycles
from .metrics import activity_fraction, build_health_masks, delete_edible, edible_count, material_counts


@tensor_record
class HealthReport(TensorRecord):
    """Windowed health measurements from one rollout.

    `activity_per_window` and `edible_per_window` hold one entry per
    window. `material_history` counts the whole grid at tick zero
    and at each window end, with materials on the last axis.
    `cycles` holds the accumulated event totals, and `final_counts`
    and `final_cells` describe the last tick.
    """

    activity_per_window: Tensor
    edible_per_window: Tensor
    cycles: CycleCounts
    final_counts: Tensor
    final_cells: Cells
    material_history: Tensor


def measure_health(
    cells: Cells,
    chem: Chemistry,
    key: Tensor,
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

    shape = (*cells.material.shape[:-3], n_windows)
    activity = cells.material.new_empty(shape, dtype=torch.float32)
    edible = cells.material.new_empty(shape, dtype=torch.int32)
    history = cells.material.new_empty((*shape[:-1], n_windows + 1, len(chem.names)), dtype=torch.int32)
    history[..., 0, :] = material_counts(cells.material, len(chem.names))
    seen = cells.material.new_zeros(shape[:-1], dtype=torch.bool)
    counts = _zero_counts(cells.material)
    tick = 0
    for window in range(n_windows):
        start_material = cells.material
        for _ in range(window_ticks):
            nxt = run_tick(cells, chem, key, tick, rates=rates)
            counts, seen = detect_tick_cycles(cells, nxt, chem, masks, counts, seen)
            cells = nxt
            tick += 1
        activity[..., window] = activity_fraction(start_material, cells.material)
        edible[..., window] = edible_count(cells.material, masks)
        history[..., window + 1, :] = material_counts(cells.material, len(chem.names))
    return HealthReport(
        activity_per_window=activity,
        edible_per_window=edible,
        cycles=counts,
        final_counts=history[..., -1, :],
        final_cells=cells,
        material_history=history,
    )


@tensor_record
class RecoveryReport(TensorRecord):
    """Edible recovery after deleting every edible cell.

    `edible_start` counts edible interior cells before deletion,
    `edible_after_delete` counts them right after (zero by
    construction), and `edible_final` counts them at the end of the
    rollout. `recovery_ratio` is the final count over the larger of
    the start count and 1.
    """

    edible_start: Tensor
    edible_after_delete: Tensor
    edible_final: Tensor
    recovery_ratio: Tensor
    edible_per_window: Tensor


def measure_recovery(
    cells: Cells,
    chem: Chemistry,
    key: Tensor,
    n_windows: int,
    window_ticks: int = 100,
    rates: tuple[int, ...] | None = DEFAULT_PASS_RATES,
) -> RecoveryReport:
    """Delete all edible cells, roll out, and measure how food returns."""
    masks = build_health_masks(chem)
    edible_start = edible_count(cells.material, masks)
    cleared = delete_edible(cells, chem, masks)
    edible_after_delete = edible_count(cleared.material, masks)
    edible = edible_start.new_empty((*edible_start.shape, n_windows))
    edible_final = edible_after_delete
    for window in range(n_windows):
        cleared = run_ticks(cleared, chem, key, window * window_ticks, window_ticks, rates=rates)
        edible_final = edible_count(cleared.material, masks)
        edible[..., window] = edible_final
    return RecoveryReport(
        edible_start=edible_start,
        edible_after_delete=edible_after_delete,
        edible_final=edible_final,
        recovery_ratio=edible_final.float() / edible_start.clamp_min(1),
        edible_per_window=edible,
    )
