"""Adapt Sim's rotated orchard for two independent seasonal foragers on the lower ground."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, with_plant_energy
from evolutionary_neural_networks.scenarios.tasks.step_up import build_step_up_cells, step_up_chem
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_map, tree_stack

FLOOR = 3
TOP = FLOOR + 2


def _ridge(material, chem, base, upper, first, top):
    # A partner can support a jump. Separate the starts to make that shortcut harder.
    along = int(np.ptp(np.argwhere(base)[:, 1]) > 0)
    size = base.shape[along]
    coord = np.indices(base.shape)[along]
    cut = size // 2
    start = first[0, 2 * along]
    cut -= int(start == cut)
    ridge = (coord == cut) & ~upper & (material[:, FLOOR, :] != chem.names.index("bedrock"))
    x, z = np.nonzero(ridge)
    material[x, 1 : top + 1, z] = chem.names.index("rock")
    return (coord < cut) != (start < cut)


def check_apron(width, strict):
    if type(width) is not int or width not in (1, 2):
        raise ValueError("Choose an apron width of one or two cells")
    if width == 2 and not strict:
        raise ValueError("The wide apron needs strict maps or a fixed, separated orchard with zero footholds")


def check_tall_fraction(fraction, enabled):
    if type(fraction) not in (float, int) or not 0 <= fraction <= 1:
        raise ValueError("Use a tall ledge fraction between zero and one")
    if fraction and not enabled:
        raise ValueError("Tall ledges require strict maps or a terrace orchard")


def _widen(material, chem, base, opposite, vacant):
    """Keep starts and fruit paired. Preserve the brick count and leave a supply on each side of the ridge."""
    floor = material[:, FLOOR, :]
    brick = chem.names.index("brick")
    original = np.argwhere(floor == brick)
    axis = int(np.ptp(np.nonzero(base)[0]) > 0)
    row = np.nonzero(base)[axis][0]
    # Retain legal bricks first, then fill from the same seeded permutation used to select the second start.
    sites = np.concatenate((original, vacant))
    sites = sites[np.abs(sites[:, axis] - row) >= 2]
    count = len(original)
    side = opposite[sites[:, 0], sites[:, 1]]
    if count < 2 or len(sites) < count or not side.any() or side.all():
        raise ValueError("Not enough space for bricks on both sides of the orchard")
    other = np.flatnonzero(side != side[0])[0]
    if other >= count:
        sites[count - 1] = sites[other]
    floor[floor == brick] = chem.names.index("air")
    floor[tuple(sites[:count].T)] = brick


def orchard(grid, chem, seed, footholds, lowland, fixed, separate=False, *, apron_width=1, ledge_height=2):
    """Keep starts and loose bricks identical as the number of existing steps changes."""
    check_apron(apron_width, fixed and separate and not footholds)
    cells, first, meta = build_step_up_cells(grid, chem, seed, ledge_height=ledge_height)
    rng = np.random.default_rng([seed, 5719])
    material = cells.material.numpy()
    base = meta["apron_mask"]
    upper = meta["plateau_mask"]
    top = meta["top_y"]
    opposite = _ridge(material, chem, base, upper, first, top) if separate else None
    free = ~base & (material[:, FLOOR, :] == chem.names.index("air"))
    free[first[0, 0], first[0, 2]] = False
    sites = rng.permutation(np.argwhere(free))
    if len(sites) <= lowland:
        raise ValueError("Too few empty sites below the cliff for both bodies and lowland crops")
    if opposite is not None:
        candidates = np.flatnonzero(opposite[sites[:, 0], sites[:, 1]])
        if not len(candidates):
            raise ValueError("No free starting position across the ridge")
        i = candidates[0]
        sites[[0, i]] = sites[[i, 0]]
    x, z = sites[0]
    spawn = np.array([first[0], [x, FLOOR, z]], dtype=np.int32)
    if apron_width == 2:
        _widen(material, chem, base, opposite, sites[1:])
    x, z = rng.permutation(np.argwhere(base & (material[:, FLOOR, :] == chem.names.index("air"))))[:footholds].T
    material[x, FLOOR, z] = chem.names.index("brick")
    if not fixed:
        x, z = sites[1 : 1 + lowland].T
        material[x, FLOOR, z] = chem.names.index("seed")
        # Leave the cliff face rock. Only the interior of the orchard can grow new crops.
        rim = np.zeros_like(base)
        for axis in (0, 1):
            for sign in (-1, 1):
                rim |= np.roll(base, sign, axis)
        x, z = np.nonzero(upper & ~rim)
        material[x, top - 1, z] = chem.names.index("soil")
    return cells, spawn, meta


class _OrchardEvaluator(ForagingEvaluator):
    def __init__(self, chem, cfg, game):
        super().__init__(chem, cfg, game.steps)
        self.game = game

    def _terrain(self, seeds):
        host = self._chem.cpu()
        game = self.game
        worlds = [
            orchard(
                self._cfg.grid,
                host,
                seed,
                game.footholds,
                game.lowland,
                game.fixed,
                game.separate,
                apron_width=game.apron_width,
                ledge_height=game.ledge_height(seed),
            )
            for seed in seeds
        ]
        cells, starts, _ = zip(*worlds, strict=True)
        return tree_map(lambda x: x.to(self._chem.state.device), tree_stack(cells)), list(starts)


@dataclass(frozen=True)
class Terraces(Ecosystem):
    """Add optional initial steps and lowland crops to rotated cliffs of either height."""

    footholds: int = 0
    lowland: int = 0
    fixed: bool = False
    allow_place: bool = True
    separate: bool = False
    apron_width: int = 1
    tall_ledge_fraction: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        check_apron(self.apron_width, self.fixed and self.separate and not self.footholds)
        check_tall_fraction(self.tall_ledge_fraction, True)
        nx, _, nz = self.grid
        if nx != nz or nx < 12 or not 0 <= self.footholds <= nx - 2 - self.separate:
            raise ValueError("Use a square orchard at least 12 cells wide with at most one step per interior column")
        if self.lowland < 0 or (self.fixed and self.lowland):
            raise ValueError("Lowland seed count must be nonnegative and zero for the fixed orchard")
        if self.density or self.habitat != "ecosystem":
            raise ValueError("Terraces replace habitat and extra food. Use lowland seeds to vary supply.")

    @property
    def layout(self):
        return dict(super().layout, habitat="terraces", spawn="lowland")

    @property
    def config(self):
        cfg = super().config
        return replace(cfg, body=replace(cfg.body, allow_place=self.allow_place))

    def ledge_height(self, seed):
        # A separate stream keeps terrain assignment independent of the mix cycle and spawn draws.
        if not self.tall_ledge_fraction:
            return 2
        return 2 + int(np.random.default_rng([int(seed), 5921]).random() < self.tall_ledge_fraction)

    def plateau(self, cells, chem, seeds):
        """Exclude the separating ridge and the shell from the original high ground."""
        material = cells.material
        heights = [FLOOR + self.ledge_height(seed) for seed in seeds]
        top = torch.tensor(heights, dtype=torch.int32, device=material.device)
        world = torch.arange(len(seeds), device=material.device)
        rock = chem.names.index("rock")
        return (material[:, :, FLOOR, :] == rock) & (material[world, :, top, :] != rock), top

    def _environment(self, cfg):
        chem = with_plant_energy(compile_catalog(), PLANT_ENERGY)
        if self.fixed:
            chem = step_up_chem(chem)
        return chem, _OrchardEvaluator(chem, cfg, self)
