"""Cell scores for scripted agents: which seen cells look like food, water, seeds or planting spots.

Layer 7, inside the `scripted` package. Works on the sense patch layout in the `agents.py` docstring. Names no
material and imports no project module.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import pad

_LIQUID_STATE, _POWDER_STATE = 2.0 / 3.0, 1.0 / 3.0

# Channels 0 to 4 (RGB, state, log density) of what the room holds: sky, soil, stone, the outer shell and water.
_ROOM = ((0.667, 0.784, 0.922, 1.0, 0.079), (0.431, 0.314, 0.196, 0.333, 0.709))
_ROOM += ((0.510, 0.510, 0.529, 0.0, 0.790), (0.235, 0.235, 0.255, 0.0, 0.852))
_WATER = (0.157, 0.392, 0.863, 0.667, 0.691)
_BERM, _SEED = (0.706, 0.471, 0.353, 0.333, 0.724), (0.784, 0.667, 0.314, 0.333, 0.680)
_PLANT, _FRUIT = (0.275, 0.686, 0.314, 0.0, 0.669), (0.882, 0.314, 0.275, 0.0, 0.680)


@cache
def _share_weights(target: tuple[float, ...], room: tuple[tuple[float, ...], ...], device: torch.device) -> Tensor:
    """Return the least-norm affine weights that read 1 on the target and 0 on each prototype of the room."""
    rows = np.asarray([(*row, 1.0) for row in (target, *room)])
    return torch.tensor(np.linalg.pinv(rows)[:, 0], device=device, dtype=torch.float32)


def _patches(obs) -> tuple[Tensor, Tensor]:
    return obs.spatial[:27], obs.spatial[27:]


def _edible_scores(
    cells: Tensor, protos: Tensor, far: bool = False, *, rays: bool = False, sharp: bool = False
) -> Tensor:
    rgb = cells[:, :3]
    dist = ((rgb[:, None, :] - protos[None, :, :]) ** 2).sum(dim=-1)
    sharpness = 16.0 if (rays or sharp) else 4.0
    prox = torch.exp(-sharpness * dist.amin(dim=1))
    ok = ((cells[:, 3] < 0.98) if far else (cells[:, 3] <= 0.5)) & (cells[:, 5] <= 0.4)
    if rays:
        ok = ok & (cells[:, 7] > 0.0)
    return torch.where(ok, prox + 0.25 * cells[:, 7], -1.0)


def _brick_scores(cells: Tensor, far: bool = False) -> Tensor:
    """Score terracotta solids: warm, red-dominant, not too bright."""
    red, green, blue = cells[:, 0], cells[:, 1], cells[:, 2]
    warm = (red > green + 0.15) & (red > blue + 0.25) & (red < 0.78)
    if far:
        ok = warm & (cells[:, 3] < 0.98) & (cells[:, 5] <= 0.4)
    else:
        ok = warm & (cells[:, 3] < 0.1) & (cells[:, 5] <= 0.4)
    return torch.where(ok, red - blue, -1.0)


def _food_scores(cells: Tensor, protos: Tensor, far: bool = False) -> Tensor:
    """Score food, but never a brick: terracotta is close to the red fruit prototype."""
    return torch.where(_brick_scores(cells, far) > 0.15, -1.0, _edible_scores(cells, protos, far))


def _liquid_mask(cells: Tensor) -> Tensor:
    return (torch.abs(cells[:, 3] - _LIQUID_STATE) < 0.1) & (cells[:, 2] > cells[:, 0] + 0.15)


def _powder_mask(cells: Tensor) -> Tensor:
    return torch.abs(cells[:, 3] - _POWDER_STATE) < 0.09


def _berm_candidates(cells: Tensor) -> Tensor:
    """Score aimable body-level cells (22, 14, 12) that are cool powder and not a loose golden seed.

    The berm hides the water behind it, so a berm must not need visible water.
    """
    indices = torch.arange(27, device=cells.device)
    side = (indices == 22) | (indices == 14) | (indices == 12)
    cand = _powder_mask(cells) & (cells[:, 5] <= 0.4) & (_seed_scores(cells) <= 0.15)
    return torch.where(side & cand, 1.0, -1.0)


def _far_share(cells: Tensor, weights: Tensor) -> Tensor:
    """Return the share of one material in each body-level far block; other blocks get -1.

    A far block is the mean of the cells in view, so one target cell among sky and soil barely moves its color.
    The weights cancel the rest of the room and leave the target share.
    """
    body_level = ((torch.arange(27, device=cells.device) % 9) // 3) == 1
    ok = body_level & (cells[:, 4] > 0.0) & (cells[:, 5] <= 0.4)
    return torch.where(ok, cells[:, :5] @ weights[:5] + weights[5], -1.0)


def _far_berm_scores(cells: Tensor) -> Tensor:
    # The berm hides the water, so the background lacks water until the first dig.
    return _far_share(cells, _share_weights(_BERM, _ROOM, cells.device))


def _far_seed_scores(cells: Tensor) -> Tensor:
    return _far_share(cells, _share_weights(_SEED, (*_ROOM, _WATER), cells.device))


def _far_plant_scores(cells: Tensor) -> Tensor:
    return _far_share(cells, _share_weights(_PLANT, (*_ROOM, _WATER), cells.device))


def _far_food_scores(cells: Tensor) -> Tensor:
    """Return the share of the most common food in each body-level far block; other blocks get -1."""
    room = (*_ROOM, _WATER)
    shares = [_far_share(cells, _share_weights(food, room, cells.device)) for food in (_FRUIT, _PLANT, _SEED)]
    return torch.stack(shares).amax(dim=0)


def _seed_scores(cells: Tensor) -> Tensor:
    ok = _powder_mask(cells) & (cells[:, 5] <= 0.4)
    golden = (cells[:, 0] - cells[:, 2]) + (cells[:, 1] - cells[:, 2]) - 1.5 * cells[:, 2]
    return torch.where(ok, golden, -1.0)


def _place_scores(cells: Tensor) -> Tensor:
    """Plant cells: air above damp powder. Moisture darkens a cell, and a seed on dry soil does not sprout."""
    damp = _powder_mask(cells) & (cells[:, 0] < 0.40)
    below_damp = pad(damp.reshape(3, 3, 3)[:, :-1, :], (0, 0, 1, 0))
    airlike = (cells[:, 3] > 0.9) & (cells[:, 5] < 0.2)
    return torch.where(airlike & below_damp.reshape(27), 1.0, -1.0)


def _far_liquid_scores(cells: Tensor) -> Tensor:
    blue = cells[:, 2] - cells[:, 0]
    return torch.where((cells[:, 3] < 0.92) & (blue > 0.22), blue, -1.0)
