"""Estimate how many parallel rounds exact action resolution needs, for the proposed ADR 0025.

Two bodies conflict when their action footprints can overlap, here a
Chebyshev floor distance of at most `--reach`. The default of 7 comes
from a move, an aim, and a push of one cell each for both bodies, plus
one cell for the sound bins of two cells. A body can resolve in
round `r` when every conflicting body earlier in the drawn order
resolved before round `r`. The round count is the longest such chain.
The sequential loop in `matter/agents/actions.py` runs one iteration
for each body instead.
"""

import argparse
import json

import numpy as np


def rounds_needed(pos: np.ndarray, order: np.ndarray, reach: int) -> int:
    """Return the longest chain of conflicting bodies in the drawn order."""
    conflict = np.abs(pos[:, None, :] - pos[None, :, :]).max(axis=-1) <= reach
    rank = np.full(len(pos), -1)
    for body in order:
        earlier = conflict[body] & (rank >= 0)
        rank[body] = rank[earlier].max() + 1 if earlier.any() else 0
    return int(rank.max()) + 1


def uniform(rng: np.random.Generator, side: int, count: int) -> np.ndarray:
    """Place bodies on distinct floor columns."""
    flat = rng.choice(side * side, count, replace=False)
    return np.stack([flat // side, flat % side], axis=1)


def clustered(rng: np.random.Generator, side: int, count: int, group: int = 8) -> np.ndarray:
    """Place bodies in groups of `group` within 3 cells of a shared site, as at a food source."""
    sites = rng.integers(3, side - 3, (count // group, 2))
    return np.repeat(sites, group, axis=0) + rng.integers(-3, 4, (count, 2))


def main(argv=None) -> list[dict]:
    """Print the mean and maximum round count for each floor size and layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reach", type=int, default=7, help="largest floor distance at which two bodies conflict")
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(0)
    rows = []
    for side, count in ((30, 16), (62, 64), (126, 256), (254, 1024)):
        for layout in (uniform, clustered):
            depths = [
                rounds_needed(layout(rng, side, count), rng.permutation(count), args.reach) for _ in range(args.trials)
            ]
            row = {"floor": side, "bodies": count, "layout": layout.__name__, "sequential_iterations": count}
            rows.append(row | {"mean_rounds": float(np.mean(depths)), "max_rounds": max(depths)})
    print(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    main()
