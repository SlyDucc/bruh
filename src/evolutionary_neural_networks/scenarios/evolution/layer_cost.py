"""Charge growing genomes for inherited depth in the units of each stage's training fitness."""

import numpy as np

from evolutionary_neural_networks.brains.growing.config import layer_capacity
from evolutionary_neural_networks.tensors import as_numpy


def _rate(args, lifetime: bool) -> float:
    explicit = getattr(args, "layer_cost", None)
    if explicit is not None:
        return float(explicit)
    if lifetime or getattr(args, "selection", None) == "memory" or getattr(args, "food_weight", 1.0) == 0.0:
        return 0.001
    return 0.001 * max(1.0, args.steps * args.survival_weight)


def layer_counts(genomes, pop: int) -> np.ndarray:
    """Return inherited depths in population order. Legacy brains use all of their storage."""
    if "layer_count" in genomes:
        return as_numpy(genomes["layer_count"], dtype=np.int64)
    return np.full(pop, layer_capacity(genomes), dtype=np.int64)


def layer_cost(args, genomes, *, lifetime: bool = False) -> np.ndarray:
    """Charge once for each hidden layer after the first, including inherited layers with closed gates."""
    if not isinstance(genomes, dict) or not ("layer_count" in genomes or "layer_gate" in genomes):
        return np.zeros(args.pop)
    depth = layer_counts(genomes, args.pop)
    return _rate(args, lifetime) * np.maximum(depth - 1, 0)
