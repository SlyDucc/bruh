"""Allow a depth trial after sustained fitness gains level off near their peak."""

import math
from collections import deque
from statistics import mean, stdev
from typing import NamedTuple


def _window_size(window: int) -> int:
    if not isinstance(window, int) or window < 2:
        raise ValueError("The fitness window must contain at least two generations")
    return window


class _Block(NamedTuple):
    mean: float
    se: float

    def threshold_for(self, other: "_Block") -> float:
        return self.mean + 3 * math.hypot(self.se, other.se)

    def validate(self, baseline: "_Block | None") -> None:
        if self.se < 0 or not math.isfinite(self.mean - 2 * self.se) or not math.isfinite(self.mean + self.se):
            raise ValueError("Invalid fitness block")
        if baseline is not None and not math.isfinite(baseline.threshold_for(self)):
            raise ValueError("Fitness threshold must be finite")


class DepthProgress:
    """Compare nonoverlapping blocks of population fitness against the opening block."""

    def __init__(self, window: int = 64):
        self.window = _window_size(window)
        self.reset()

    def reset(self) -> None:
        self._pending: list[float] = []
        self._baseline: _Block | None = None
        self._recent: deque[_Block] = deque(maxlen=3)
        self._peak_lower = 0.0

    def observe(self, fitness_mean: float) -> None:
        if not math.isfinite(fitness_mean):
            raise ValueError("Mean fitness must be finite")
        if len(self._pending) + 1 < self.window:
            self._pending.append(float(fitness_mean))
            return
        scores = [*self._pending, float(fitness_mean)]
        block = _Block(mean(scores), stdev(scores) / math.sqrt(self.window))
        block.validate(self._baseline)
        self._pending.clear()
        lower = block.mean - 2 * block.se
        if self._baseline is None:
            self._baseline = block
            self._peak_lower = lower
        else:
            self._recent.append(block)
            self._peak_lower = max(self._peak_lower, lower)

    @property
    def threshold(self) -> float | None:
        """Return the parent fitness threshold from the last complete comparison."""
        if self._baseline is None or not self._recent:
            return None
        return self._baseline.threshold_for(self._recent[-1])

    @property
    def ready(self) -> bool:
        baseline = self._baseline
        if self._pending or baseline is None or len(self._recent) < 3:
            return False
        first, _, last = self._recent
        return (
            all(block.mean > baseline.threshold_for(block) for block in self._recent)
            and abs(last.mean - first.mean) <= math.hypot(first.se, last.se)
            and last.mean + last.se >= self._peak_lower
        )

    def snapshot(self) -> dict:
        return {
            "window": self.window,
            "pending": self._pending.copy(),
            "baseline": list(self._baseline) if self._baseline else None,
            "recent": [list(block) for block in self._recent],
            "peak_lower": self._peak_lower,
        }

    def restore(self, state: dict, *, generations: int | None = None) -> None:
        window = _window_size(state["window"])
        pending = list(state["pending"])
        peak_lower = state["peak_lower"]
        if len(pending) >= window or len(state["recent"]) > 3:
            raise ValueError("Invalid fitness history length")
        if not all(math.isfinite(x) for x in [*pending, peak_lower]):
            raise ValueError("Fitness history must be finite")
        baseline = _Block(*state["baseline"]) if state["baseline"] is not None else None
        recent = [_Block(*block) for block in state["recent"]]
        # Older blocks can drop out of the rolling history. The saved blocks must still fit the run.
        blocks = int(baseline is not None) + len(recent)
        if generations is not None and blocks * window + len(pending) > generations:
            raise ValueError("Saved fitness blocks contain more generations than the run")
        if baseline is None and recent:
            raise ValueError("Missing fitness baseline")
        if baseline is not None:
            baseline.validate(None)
            for block in recent:
                block.validate(baseline)
        self.window = window
        self._pending = pending
        self._peak_lower = peak_lower
        self._baseline = baseline
        self._recent = deque(recent, maxlen=3)
