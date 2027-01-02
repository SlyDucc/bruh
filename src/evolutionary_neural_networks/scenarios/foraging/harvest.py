"""Add seasonal fruit to unoccupied sites in raised orchards or on the plain."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging.mixed_terrain import _margin
from evolutionary_neural_networks.scenarios.foraging.weather import season
from evolutionary_neural_networks.sim_adapter.agents.bodies import occupied_sites


def _schedule(seed, steps, every, jitter):
    # One opportunity in each window. Changing the date keeps the draw for the fruit sites independent.
    starts = np.arange(0, steps, every)
    rng = np.random.default_rng([int(seed), 8147])
    return starts + every // 2 + rng.integers(-jitter, jitter + 1, size=len(starts))


def _sites(seed, side, height):
    x, z = np.nonzero(_margin(side, seed) <= 0)
    return np.random.default_rng([int(seed), 8148]).permutation(x * height * side + z)


def _plain_sites(seed, side, height):
    """Draw a small set of perennial ground patches before seeing any bodies or their actions."""
    interior = side - 2
    rng = np.random.default_rng([int(seed), 8148])
    x, z = np.divmod(rng.permutation(interior**2)[: max(4, interior**2 // 12)], interior)
    return ((x + 1) * height + 3) * side + z + 1


@dataclass(frozen=True)
class Harvest:
    """Keep each map's dates and site order independent of the batch and its occupants."""

    every: int
    dates: Tensor
    sites: Tensor
    air: int
    soil: int
    rock: int
    fruit: int
    legacy_cells: bool = False

    @classmethod
    def plain(cls, game, cells, chem, seeds, every, jitter, climate):
        """Keep native ecology running all year, with extra harvests suspended during peak cold."""
        _, side, height, _ = cells.material.shape
        device = cells.material.device
        dates = torch.as_tensor(np.stack([_schedule(s, game.steps, every, jitter) for s in seeds]), device=device)
        _, cold = season(dates, climate)
        sites = np.stack([_plain_sites(s, side, height) for s in seeds])
        air, soil, fruit = (chem.names.index(name) for name in ("air", "soil", "fruit"))
        return cls(every, dates.masked_fill(cold >= 1, -1), torch.as_tensor(sites, device=device), air, soil, -1, fruit)

    @classmethod
    def prepare(cls, game, cells, chem, seeds, every, jitter):
        enabled = np.array([game.kind(seed) in ("cliff", "slope") for seed in seeds])
        if not enabled.any():
            return None
        _, side, height, _ = cells.material.shape
        _, top = game.plateau(cells, chem, seeds)
        dates = np.stack([_schedule(seed, game.steps, every, jitter) for seed in seeds])
        dates[~enabled] = -1
        offsets = np.stack([_sites(seed, side, height) for seed in seeds])
        sites = torch.as_tensor(offsets, device=top.device) + top[:, None] * side
        kinds = (chem.names.index(name) for name in ("air", "soil", "rock", "fruit"))
        return cls(every, torch.as_tensor(dates, device=top.device), sites, *kinds)

    def additions(self, state):
        """Find space for two fruit without displacing bodies, crops or construction."""
        material = state.cells.material
        side = material.shape[-1]
        step = state.step.long()[:, None]
        window = step // self.every
        due = self.dates.gather(1, window) == step
        width = self.sites.size(1)
        order = (torch.arange(width, device=step.device) + 2 * window) % width
        sites = self.sites.gather(1, order)
        occupied = occupied_sites(state.bodies, sites, material.shape, legacy_cells=self.legacy_cells)
        flat = material.flatten(1)
        free = due & (flat.gather(1, sites) == self.air) & ~occupied
        ground = flat.gather(1, sites - side)
        # A full canopy can cover every soil cell. Fill any shortfall on the bare rock rim.
        orchard = free & (ground == self.soil)
        rim = free & (ground == self.rock)
        chosen = (orchard & (orchard.cumsum(1) <= 2)) | (rim & (rim.cumsum(1) + orchard.sum(1, keepdim=True) <= 2))
        return torch.zeros_like(flat, dtype=torch.bool).scatter_(1, sites, chosen).view_as(material)

    def apply(self, state):
        cells = state.cells
        added = self.additions(state)
        edits = {"material": cells.material.masked_fill(added, self.fruit)}
        for name in ("age", "burn", "charge", "dig_progress", "moisture"):
            field = getattr(cells, name)
            if field is not None:
                edits[name] = field.masked_fill(added, 0)
        return state.replace(cells=cells.replace(**edits))
