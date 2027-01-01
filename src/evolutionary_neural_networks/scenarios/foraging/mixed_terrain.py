"""Combine unmodified ecosystems, raised orchards with two access routes and strict step-up worlds."""

import math
from dataclasses import dataclass, replace
from itertools import groupby

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.environments import (
    build_ecosystem_cells,
    safe_spawn_spots,
    spawn_pos,
)
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.terraces import Terraces, check_apron, check_tall_fraction
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, with_plant_energy
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.generation import sample_spawns
from evolutionary_neural_networks.tensors import tree_map, tree_stack

KINDS = ("ecosystem", "cliff", "slope", "strict")


def cycle(weights):
    """Reduce integer proportions so every complete cycle contains the exact requested shares."""
    if len(weights) != len(KINDS) or any(type(n) is not int or n < 0 for n in weights) or not any(weights):
        raise ValueError("Choose four nonnegative map weights with a positive sum")
    divisor = math.gcd(*weights)
    return tuple(n // divisor for n in weights)


def _margin(side, seed):
    # Daylight moves along x. The edge receives more light when the central pond is in winter.
    rng = np.random.default_rng([int(seed), 4727])
    span = max(5, side // 4)
    x, z = np.indices((side, side))
    if rng.integers(2):
        x = side - x - 1
    start = int(rng.integers(3, side - span - 2))
    margin = np.maximum(x - span, np.maximum(start - z, z - start - span + 1))
    shell = (x == 0) | (z == 0) | (z == side - 1) | (x == side - 1)
    return np.where(shell, side, margin)


def _grade(cells, chem, margin):
    """Match the orchard's base to the local terrain and leave a level strip along its wall."""
    material = cells.material.numpy()
    ground = [chem.names.index(name) for name in ("rock", "soil", "clay", "water")]
    band = margin == 2
    levels = np.isin(material.transpose(0, 2, 1)[band], ground) * np.arange(material.shape[1])
    floor = int(np.clip(np.median(levels.max(1)), 3, material.shape[1] - 6))
    x, z = np.nonzero(margin <= 2)
    area = (x, slice(1, -1), z)
    material[area] = chem.names.index("air")
    material[x, 1 : floor + 1, z] = chem.names.index("soil")
    cells.temp[torch.from_numpy(x), 1:-1, torch.from_numpy(z)] = float(chem.start_temp[chem.names.index("air")])
    for field in (cells.age, cells.burn, cells.charge, cells.moisture):
        if field is not None:
            field.numpy()[area] = 0
    x, z = np.nonzero(margin <= 0)
    material[x, floor + 1 : floor + 3, z] = chem.names.index("rock")
    x, z = np.nonzero(margin < 0)
    material[x, floor + 2, z] = chem.names.index("soil")
    if cells.moisture is not None:
        # Restore the initial soil saturation after rebuilding the columns (Sim ecosystem generator).
        wet = round(255 * 0.35 * float(chem.water_capacity[chem.names.index("soil")]))
        a, b = np.nonzero(margin <= 2)
        cells.moisture.numpy()[a, 1 : floor + 1, b] = wet
        cells.moisture.numpy()[x, floor + 2, z] = wet
    return floor


def _stock(cells, chem, seed, margin, floor):
    rng = np.random.default_rng([int(seed), 3742])
    material = cells.material.numpy()
    orchard = rng.permutation(np.argwhere(margin < 0))
    x, z = orchard[: len(orchard) // 2].T
    material[x, floor + 3, z] = chem.names.index("fruit")
    x, z = orchard[len(orchard) // 2 :: 2].T
    material[x, floor + 3, z] = chem.names.index("seed")
    # Leave the first strip empty for construction and scatter carryable bricks one strip farther out.
    sites = rng.permutation(np.argwhere(margin == 2))
    x, z = sites[: len(sites) // 3].T
    material[x, floor + 1, z] = chem.names.index("brick")
    steps = np.argwhere(margin == 1)
    along = steps[steps[:, 0] == steps[:, 0].max()] if margin[1].min() <= 0 else steps[steps[:, 0] == steps[:, 0].min()]
    first = int(rng.integers(1, len(along) - 2))
    return along[first : first + 2]


def ecosystem_map(grid, chem, seed, kind):
    """Build paired cliff and slope maps with identical spawns, crops and construction materials."""
    cells = build_ecosystem_cells(grid, chem, seed)
    if kind == "ecosystem":
        return cells, spawn_pos(cells, chem, 2, "random", seed)
    margin = _margin(grid.size_x, seed)
    floor = _grade(cells, chem, margin)
    steps = _stock(cells, chem, seed, margin, floor)
    spots = safe_spawn_spots(cells, chem)
    outside = margin[spots[:, 0], spots[:, 2]] > 1
    starts = sample_spawns(spots[outside], 2, int(seed))
    if kind == "slope":
        x, z = steps.T
        cells.material.numpy()[x, floor + 1, z] = chem.names.index("rock")
    return cells, starts


class _MixedEvaluator(ForagingEvaluator):
    def __init__(self, chem, cfg, game):
        super().__init__(chem, cfg, game.steps)
        self.game = game

    def _terrain(self, seeds):
        host = self._chem.cpu()
        worlds = [ecosystem_map(self._cfg.grid, host, seed, self.game.kind(seed)) for seed in seeds]
        cells, starts = zip(*worlds, strict=True)
        return tree_map(lambda x: x.to(self._chem.state.device), tree_stack(cells)), list(starts)


@dataclass(frozen=True)
class MixedTerrain(Ecosystem):
    """Assign terrain by world seed and use each terrain's own chemistry throughout the agent's life."""

    weights: tuple[int, ...] = (10, 5, 3, 2)
    allow_place: bool = True
    apron_width: int = 1
    tall_ledge_fraction: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "weights", cycle(self.weights))
        check_apron(self.apron_width, self.weights[3] > 0)
        check_tall_fraction(self.tall_ledge_fraction, self.weights[3] > 0)
        if self.grid[0] != self.grid[2] or self.grid[0] < 12 or self.grid[1] < 10:
            raise ValueError("The orchard mix uses square worlds at least 12 cells wide and 10 cells tall")
        if self.habitat != "ecosystem" or self.density:
            raise ValueError("Use the ecosystem habitat without extra food for an orchard mix")

    def kind(self, seed):
        index = int(seed) % sum(self.weights)
        for name, count in zip(KINDS, self.weights, strict=True):
            if index < count:
                return name
            index -= count
        raise AssertionError("Invalid map cycle")

    @property
    def layout(self):
        kinds = [name for name, n in zip(KINDS, self.weights, strict=True) if n]
        spawn = "random"
        if "strict" in kinds:
            spawn = "mixed" if len(kinds) > 1 else "lowland"
        return dict(super().layout, habitat=",".join(kinds), spawn=spawn)

    @property
    def config(self):
        cfg = super().config
        return replace(cfg, body=replace(cfg.body, allow_place=self.allow_place))

    def _environment(self, cfg):
        chem = with_plant_energy(compile_catalog(), PLANT_ENERGY)
        return chem, _MixedEvaluator(chem, cfg, self)

    def strict(self):
        return Terraces(
            self.steps,
            self.interval,
            0,
            grid=self.grid,
            season_steps=self.season_steps,
            fixed=True,
            separate=True,
            inventory_size=self.inventory_size,
            apron_width=self.apron_width,
            tall_ledge_fraction=self.tall_ledge_fraction,
            allow_place=self.allow_place,
        )

    def grouped(self, pairs):
        # Separate the two chemistry tables before batching so small strict groups can share a rollout.
        return sorted(pairs, key=lambda pair: self.kind(pair[0]) == "strict")

    def worlds(self, agent, pairs, *, layouts=None):
        for fixed, group in groupby(pairs, key=lambda pair: self.kind(pair[0]) == "strict"):
            game = self.strict() if fixed else super()
            yield from game.worlds(agent, list(group), layouts=layouts)

    def plateau(self, cells, chem, seeds):
        """Return the original orchard footprint and the height above its rim for each replay."""
        material = cells.material
        count, side, _, _ = material.shape
        if self.kind(seeds[0]) == "strict":
            return self.strict().plateau(cells, chem, seeds)
        mask = np.zeros((count, side, side), dtype=bool)
        for i, seed in enumerate(seeds):
            if self.kind(seed) != "ecosystem":
                mask[i] = _margin(side, seed) <= 0
        upper = torch.from_numpy(mask).to(material.device)
        rock = (material == chem.names.index("rock")) & upper[:, :, None, :]
        rows = torch.arange(material.shape[2], device=material.device)
        return upper, (rock.any((1, 3)) * rows).amax(1).int() + 1
