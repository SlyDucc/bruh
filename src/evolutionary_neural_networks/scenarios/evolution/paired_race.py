"""Track unbiased fresh-world paired differences against an incumbent champion across generations."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_MIN_SWAP_WORLDS = 96
DEFAULT_CHAMP_SE_GATE = 2.5
FAST_SWAP_WORLDS = 16

__all__ = [
    "DEFAULT_CHAMP_SE_GATE",
    "DEFAULT_MIN_SWAP_WORLDS",
    "FAST_SWAP_WORLDS",
    "PairedRace",
    "update_paired_stats",
]

PairedStats = tuple[int, float, float]


def update_paired_stats(prior: PairedStats, deltas: np.ndarray) -> tuple[PairedStats, float, float, float]:
    """Accumulate paired difference sums `(n, sum_d, sum_d2)` and return `(stats, mean, se, t)`."""
    n0, s1_0, s2_0 = prior
    arr = np.asarray(deltas, dtype=np.float64)
    n = n0 + len(arr)
    s1 = s1_0 + float(arr.sum())
    s2 = s2_0 + float((arr * arr).sum())
    mean_d = s1 / n
    var_d = max((s2 - s1 * s1 / n) / max(n - 1, 1), 1e-12)
    se_d = float(np.sqrt(var_d / n))
    return (n, s1, s2), mean_d, se_d, mean_d / se_d


def _validate_gate(min_swap_worlds: int, champ_se_gate: float) -> None:
    if int(min_swap_worlds) < 1:
        raise ValueError(f"min_swap_worlds must be 1 or more, got {min_swap_worlds}")
    if not math.isfinite(champ_se_gate) or champ_se_gate < 0.0:
        raise ValueError(f"champ_se_gate must be finite and 0 or more, got {champ_se_gate}")


class PairedRace:
    """Protect slot 0 with a cumulative paired-SE gate.

    Incumbent elites (`0..elites-1`) and challengers (`elites:`) are scored on the same worlds.
    With `--finalists`, screening worlds never enter these deltas, which avoids winner's curse.
    With `--paired-gate`, the training worlds that pick a child also count for it.

    A challenger replaces slot 0 after `min_swap_worlds` worlds when t is above `champ_se_gate`.
    It can replace it earlier, after `max(16, worlds per generation)` worlds, when t is above
    `max(4.5, champ_se_gate + 2)`. Returning descending sentinel scores lets
    `evolve_with_elites` preserve `[champion, slot1..slot_{elites-1}]` in exact order.
    """

    def __init__(
        self,
        elites: int,
        min_swap_worlds: int = DEFAULT_MIN_SWAP_WORLDS,
        champ_se_gate: float = DEFAULT_CHAMP_SE_GATE,
    ):
        _validate_gate(min_swap_worlds, champ_se_gate)
        self._elites = int(elites)
        self._min_swap_worlds = int(min_swap_worlds)
        self._champ_se_gate = float(champ_se_gate)
        self.champ_age = 0
        self.stats: list[PairedStats] = [(0, 0.0, 0.0)] * max(self._elites - 1, 0)

    def _collect_deltas(self, scores: np.ndarray) -> tuple[list[PairedStats], list[float], list[float], list[float]]:
        updated: list[PairedStats] = []
        means: list[float] = []
        ses: list[float] = []
        ts: list[float] = []
        for k in range(1, scores.shape[1]):
            prior = self.stats[k - 1] if k < self._elites else (0, 0.0, 0.0)
            stat, mean_d, se_d, t_d = update_paired_stats(prior, scores[:, k] - scores[:, 0])
            updated.append(stat)
            means.append(mean_d)
            ses.append(se_d)
            ts.append(t_d)
        return updated, means, ses, ts

    def _choose_elites(
        self,
        finalists: np.ndarray,
        updated: list[PairedStats],
        means: list[float],
        ses: list[float],
        ts: list[float],
        batch_worlds: int,
    ) -> tuple[list[int], bool, int]:
        counts = np.asarray([s[0] for s in updated])
        ts_arr = np.asarray(ts)
        # Allow a regular swap at `min_swap_worlds`, or a fast-track swap only on overwhelming evidence.
        fast_min = min(self._min_swap_worlds, max(FAST_SWAP_WORLDS, int(batch_worlds)))
        eligible = np.where(
            ((counts >= self._min_swap_worlds) & (ts_arr > self._champ_se_gate))
            | ((counts >= fast_min) & (ts_arr > max(4.5, self._champ_se_gate + 2.0)))
        )[0]
        if len(eligible) > 0:
            win_rel = int(eligible[np.argmax(ts_arr[eligible])])
            champ = int(finalists[win_rel + 1])
            others = sorted((k for k in range(len(updated)) if k != win_rel), key=lambda k: -means[k])
            new_elites = [champ] + [int(finalists[k + 1]) for k in others[: self._elites - 1]]
            self.stats = [(0, 0.0, 0.0)] * max(self._elites - 1, 0)
            self.champ_age = 1
            return new_elites, True, win_rel
        # Reserve half of challenger elite slots for the longest-running positive contenders (LCB > 0),
        # so noisy newcomers cannot reset sample counts before reaching `min_swap_worlds`.
        slots = self._elites - 1
        n_proven = slots // 2
        lcb = [means[k] - 0.5 * ses[k] for k in range(len(updated))]
        positive = [k for k in range(len(updated)) if lcb[k] > 0.0]
        proven = sorted(positive, key=lambda k: (updated[k][0], lcb[k]), reverse=True)[:n_proven]
        chosen = set(proven)
        explorers = sorted((k for k in range(len(updated)) if k not in chosen), key=lambda k: -means[k])[
            : slots - len(proven)
        ]
        ranked = proven + explorers
        new_elites = [int(finalists[0])] + [int(finalists[k + 1]) for k in ranked]
        self.stats = [updated[k] for k in ranked]
        self.champ_age += 1
        return new_elites, False, int(np.argmax(ts_arr))

    def observe(self, scores: np.ndarray, finalists: np.ndarray, pop: int) -> tuple[np.ndarray, dict]:
        """Update cumulative paired stats on fresh finalist scores and return `(fitness, metrics)`."""
        arr = np.asarray(scores, dtype=np.float64)
        idx = np.asarray(finalists, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != len(idx) or len(idx) <= self._elites:
            raise ValueError(f"Expected scores (worlds, len(finalists)>{self._elites}), got {arr.shape}")
        updated, means, ses, ts = self._collect_deltas(arr)
        new_elites, swapped, report_rel = self._choose_elites(idx, updated, means, ses, ts, arr.shape[0])
        fitness = np.zeros(int(pop), dtype=np.float32)
        # Keep the historical champion score when every selected challenger still scores above zero.
        champion_score = max(100, self._elites)
        fitness[new_elites] = champion_score - np.arange(self._elites, dtype=np.float32)
        metrics = {
            "champ_age": int(self.champ_age),
            "champ_swapped": int(swapped),
            "race_best_n": int(updated[report_rel][0]),
            "race_best_diff": float(means[report_rel]),
            "race_best_se": float(ses[report_rel]),
            "race_best_t": float(ts[report_rel]),
        }
        return fitness, metrics
