"""Shared limits and checks for viewer run settings: steps per tick, ticks per second, and seeds."""

from __future__ import annotations

import math

__all__ = ["MAX_MAX_TPS", "MAX_SEED", "MAX_STEPS_PER_TICK", "MIN_MAX_TPS", "check_int", "check_tps"]

MAX_STEPS_PER_TICK = 64
MIN_MAX_TPS = 0.5
MAX_MAX_TPS = 60.0
MAX_SEED = 2**32 - 1


def check_int(value, lo: int, hi: int, name: str) -> int:
    """Validate that `value` is a non-boolean integer within `[lo, hi]`."""
    if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer from {lo} to {hi}")
    return int(value)


def check_tps(value) -> float:
    """Validate that `value` is a finite number of ticks per second within the viewer range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"max_tps must be a number from {MIN_MAX_TPS} to {MAX_MAX_TPS}")
    number = float(value)
    if not math.isfinite(number) or not MIN_MAX_TPS <= number <= MAX_MAX_TPS:
        raise ValueError(f"max_tps must be a number from {MIN_MAX_TPS} to {MAX_MAX_TPS}")
    return number
