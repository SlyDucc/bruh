"""Add exposed shelves, hollow outcrops and initial wood fires to a seeded wind plain before spawning."""

from dataclasses import dataclass

import numpy as np

from evolutionary_neural_networks.scenarios.environments import EnvironmentMix


@dataclass(frozen=True)
class Outcrops(EnvironmentMix):
    cover: float = 0.0
    caves: bool = False
    embers: int = 0

    @staticmethod
    def check(habitat, grid, cover, caves, embers):
        if habitat != "wind_plain" or grid[1] < 6 or not 0 <= cover <= 1:
            raise ValueError("Outcrops require a wind plain at least six cells high and cover in [0, 1]")
        if type(caves) is not bool or (caves and (grid[1] < 7 or min(grid[0], grid[2]) < 9)):
            raise ValueError("Use a boolean cave setting and a plain at least 9 by 7 by 9 for hollow outcrops")
        if type(embers) is not int or embers < 0:
            raise ValueError("Use a nonnegative number of burning logs")

    def build(self, grid, chem, seed):
        cells = super().build(grid, chem, seed)
        if self.cover:
            self._rock(grid, chem, seed, cells)
        if self.embers:
            _light(cells, chem, seed, self.embers)
        return cells

    def _rock(self, grid, chem, seed, cells):
        material = cells.material.numpy()
        air, rock = (chem.names.index(name) for name in ("air", "rock"))
        rng = np.random.default_rng([int(seed), 8149])
        if self.caves:
            _caves(material, rng, self.cover, air, rock)
            return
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


def _light(cells, chem, seed, count):
    # Keep the stock of fuel and the terrain identical across different initial fire counts.
    wood = chem.names.index("wood")
    sites = np.flatnonzero(cells.material.numpy().ravel() == wood)
    chosen = np.random.default_rng([int(seed), 8150]).permutation(sites)[:count]
    cells.burn.numpy().flat[chosen] = int(chem.burn_ticks[wood])


def _caves(material, rng, cover, air, rock):
    # The roof spans at most two cells from a side wall. Native crops and loose logs can interrupt a wall.
    for x in range(1, material.shape[0] - 7, 8):
        for z in range(1, material.shape[2] - 7, 8):
            width = int(rng.integers(3, 5))
            depth = int(rng.integers(4, 7))
            patch = np.rot90(material[x : x + 7, 3:6, z : z + 7], int(rng.integers(4)), axes=(0, 2))
            if rng.random() >= cover:
                continue
            chamber = patch[: width + 2, :, : depth + 1]
            shell = np.ones(chamber.shape, dtype=bool)
            shell[1:-1, :2, 1:] = False
            chamber[shell & (chamber == air)] = rock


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
