"""Weather the edges of rock shelves on a seeded wind plain before choosing spawn points."""

from dataclasses import dataclass

import numpy as np

from evolutionary_neural_networks.scenarios.environments import EnvironmentMix


@dataclass(frozen=True)
class Outcrops(EnvironmentMix):
    cover: float = 0.0

    def build(self, grid, chem, seed):
        cells = super().build(grid, chem, seed)
        material = cells.material.numpy()
        air, rock = (chem.names.index(name) for name in ("air", "rock"))
        rng = np.random.default_rng([int(seed), 8149])
        # Use disjoint plots. Thinning the same seed can remove rock but cannot move a shelf, crop or loose trunk.
        for x in range(3, grid.size_x - 3, 6):
            for z in range(3, grid.size_z - 3, 6):
                wall, shelf = _rim(rng)
                if rng.random() < self.cover:
                    patch = material[x - 2 : x + 3, 3:5, z - 2 : z + 3]
                    supports = wall & (patch[:, 0] == air)
                    patch[:, 0][supports] = rock
                    patch[:, 1][supports] = rock
                    adjoining = np.zeros_like(supports)
                    adjoining[1:] |= supports[:-1]
                    adjoining[:-1] |= supports[1:]
                    adjoining[:, :-1] |= supports[:, 1:]
                    adjoining[:, 1:] |= supports[:, :-1]
                    patch[:, 1][shelf & adjoining & (patch[:, 0] == air)] = rock
        return cells


def _rim(rng):
    """Give each shelf an open side, a variable length and gaps independent of the prevailing wind."""
    wall = np.zeros((5, 5), dtype=bool)
    wall[1, 1 : rng.integers(3, 6)] = True
    wall[1 : rng.integers(2, 5), 1] = True
    wall &= rng.random(wall.shape) < 0.85
    shelf = rng.random(wall.shape) < 0.65
    shelf[0] = shelf[:, 0] = False
    turns = rng.integers(4)
    return np.rot90(wall, turns), np.rot90(shelf, turns)
