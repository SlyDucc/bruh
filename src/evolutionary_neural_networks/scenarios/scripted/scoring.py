"""Cell scores for scripted agents: which seen cells look like food, water, seeds or planting spots.

Scores use the sense patch layout in the `agents.py` docstring. Names no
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
_PLANT = (0.275, 0.686, 0.314, 0.0, 0.669)


@cache
def _prototype(values: tuple, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Upload constants during warmup so CUDA graph capture needs no host copies."""
    return torch.tensor(values, device=device, dtype=dtype)


@cache
def _share_weights(target: tuple[float, ...], room: tuple[tuple[float, ...], ...], device: torch.device) -> Tensor:
    """Fit two scores relative to air, one for the target and one for all visible matter."""
    air, *background = room
    rows = np.asarray((target, *background)) - air
    weights = np.linalg.pinv(rows)
    scores = np.stack((weights[:, 0], weights.sum(axis=1)), axis=1)
    return torch.tensor(scores, device=device, dtype=torch.float32)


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


def _berm_candidates(cells: Tensor) -> tuple[Tensor, Tensor]:
    """Distinguish diggable clay from a soil ledge at the edge of the drain."""
    indices = torch.arange(27, device=cells.device)
    side = (indices == 22) | (indices == 14) | (indices == 12)
    cand = _powder_mask(cells) & (cells[:, 5] <= 0.4) & (_seed_scores(cells) <= 0.15)
    # Compare color directions because moisture darkens all three channels together.
    colors = _prototype((_BERM[:3], _ROOM[1][:3]), cells.device, cells.dtype)
    clay, soil = torch.nn.functional.normalize(colors, dim=1).unbind()
    looks_like_clay = (cells[:, :3] @ (clay - soil)) > 0
    step = cand[22] & ~looks_like_clay[22] & (cells[25, 3] > 0.9)
    return torch.where(side & cand & looks_like_clay, 1.0, -1.0), step


def _far_share(cells: Tensor, weights: Tensor) -> Tensor:
    """Estimate the target's share of all visible cells at body level.

    Only RGB excludes air. If matter fills a fraction f of the band, its score satisfies
    f = f * color_score + state_and_density_score. Use that fraction for the target score too.
    """
    relative = cells[:, :5] - _prototype(_ROOM[0], cells.device, cells.dtype)
    color = relative[:, :3] @ weights[:3]
    bulk = relative[:, 3:] @ weights[3:]
    fraction = (bulk[:, 1] / (1 - color[:, 1]).clamp_min(1e-6)).clamp(0, 1)
    body_level = ((torch.arange(27, device=cells.device) % 9) // 3) == 1
    ok = body_level & (cells[:, 4] > 0.0) & (cells[:, 5] <= 0.4)
    return torch.where(ok, fraction * color[:, 0] + bulk[:, 0], -1.0)


def _far_berm_scores(cells: Tensor) -> Tensor:
    # The berm hides the water, so the background lacks water until the first dig.
    return _far_share(cells, _share_weights(_BERM, _ROOM, cells.device))


def _far_seed_scores(cells: Tensor) -> Tensor:
    return _far_share(cells, _share_weights(_SEED, (*_ROOM, _WATER), cells.device))


def _far_plant_scores(cells: Tensor) -> Tensor:
    return _far_share(cells, _share_weights(_PLANT, (*_ROOM, _WATER), cells.device))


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
