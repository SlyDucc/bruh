"""Set complementary fruit and seed values on a seasonal or independent resource calendar."""

import math

import numpy as np
import torch


def validate(crop_range, window):
    if crop_range is not None:
        low, high = crop_range
        if not 0 < low < high <= np.finfo(np.float32).max:
            raise ValueError("Crop energy values must be positive and increasing")
    if window is None:
        return
    if (
        crop_range is None
        or len(window) != 2
        or not all(type(v) is int for v in window)
        or not 0 < window[0] <= window[1]
    ):
        raise ValueError("Use two positive ordered crop durations with changing food values")


def segments(seed, window, steps):
    """Sample each duration independently of the preferred food, including repeats with no visible change."""
    shortest, longest = window
    clock = np.random.default_rng([int(seed), 9017])
    value = np.random.default_rng([int(seed), 9035])
    start = 0
    while start < steps:
        end = min(steps, start + int(clock.integers(shortest, longest, endpoint=True)))
        yield start, end, int(value.integers(2))
        start = end


def _random_timing(seed, window, steps):
    high = np.empty(steps, dtype=np.int64)
    for start, end, crop in segments(seed, window, steps):
        high[start:end] = crop
    return high


def _seasonal(seeds, climate, years):
    if climate.period % 4:
        raise ValueError("Expected a whole number of steps per quarter")
    draws = [np.random.default_rng([int(seed), 9035]).integers(2, size=2 * years + 1) for seed in seeds]
    quarter = climate.period // 4
    interval = math.gcd(quarter, climate.summer_steps)
    days = climate.year_steps
    ticks = np.arange(0, years * days, interval)
    phase = (ticks % days - climate.summer_steps).clip(min=0) // quarter
    index = 2 * (ticks // days) + (phase + 1) // 2
    return np.stack(draws)[:, index], interval


def nutrition(chem, seeds, climate, years, crop_range, window):
    """Keep the plant value and all other materials unchanged in every world."""
    if crop_range is None:
        return {}
    if window is None:
        flips, interval = _seasonal(seeds, climate, years)
    else:
        # Repeated variants of one map always receive the same sequence, regardless of batching.
        steps = years * climate.year_steps
        by_seed = {k: _random_timing(k, window, steps) for k in dict.fromkeys(seeds)}
        flips = np.stack([by_seed[k] for k in seeds])
        interval = 1
    quality = torch.as_tensor(flips, device=chem.energy.device)
    table = chem.energy.expand(*quality.shape, -1).clone()
    values = chem.energy.new_tensor(crop_range)
    table[..., chem.names.index("fruit")] = values[quality]
    table[..., chem.names.index("seed")] = values[1 - quality]
    return dict(plan=table, interval=interval)
