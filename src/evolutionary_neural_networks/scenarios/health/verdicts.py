"""Score activity, recovery and ecosystem cycles for ADR 0012 Gates 2 to 4."""

import numpy as np

from evolutionary_neural_networks.tensors import as_numpy


def settling_windows(requested: int, windows: int) -> int:
    """Keep at least the final observation in short runs."""
    return min(requested, max(0, windows - 1))


def activity_verdict(activity, low: float, high: float, settle: int) -> dict:
    windows = as_numpy(activity, dtype=np.float64)
    post = windows[:, settling_windows(settle, windows.shape[1]) :] if windows.ndim == 2 else windows.reshape(1, -1)
    median = float(np.median(post)) if post.size else 0.0
    fraction = float(((post >= low) & (post <= high)).mean()) if post.size else 0.0
    return {
        "pass": median > 0.0 and low <= median <= high and fraction >= 0.5,
        "median": median,
        "in_band_fraction": fraction,
        "min": float(post.min()) if post.size else 0.0,
        "max": float(post.max()) if post.size else 0.0,
        "per_seed_median": np.median(post, axis=1).tolist() if post.size else [],
        "per_seed_min": post.min(axis=1).tolist() if post.size else [],
        "per_seed_max": post.max(axis=1).tolist() if post.size else [],
    }


def recovery_verdict(ratios, after_delete) -> dict:
    per_seed = [float(v) for v in as_numpy(ratios).reshape(-1)]
    remaining = [int(v) for v in as_numpy(after_delete).reshape(-1)]
    mean = float(np.mean(per_seed)) if per_seed else 0.0
    return {
        "pass": mean >= 0.5 and not any(remaining),
        "mean_recovery_ratio": mean,
        "fraction_seeds_ratio_ge_0_5": float(np.mean([r >= 0.5 for r in per_seed])) if per_seed else 0.0,
        "per_seed_ratio": per_seed,
        "edible_after_delete": remaining,
    }


def cycle_verdict(complete) -> dict:
    results = {}
    for name in ("water", "fire", "plant"):
        done = as_numpy(complete[name]).reshape(-1)
        count = int(np.count_nonzero(done))
        fraction = count / len(done) if len(done) else 0.0
        results[name] = {"complete": count, "seeds": len(done), "fraction": fraction, "pass": fraction >= 0.5}
    return {"pass": all(cycle["pass"] for cycle in results.values()), "cycles": results}
