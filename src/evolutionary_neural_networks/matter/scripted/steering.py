"""Aim at a cell and steer scripted agents toward it (ADR 0012, section 9)."""

from __future__ import annotations

from functools import cache

import torch
from torch import Tensor

from evolutionary_neural_networks import randomness as rng

_MOVE, _NONE = 0.9, 0


@cache
def _aimable(device: torch.device) -> Tensor:
    """Sensor slots in aim priority order, shared by every policy on this device."""
    return torch.tensor((22, 14, 12, 16, 10, 17, 15, 11, 9), device=device)


@cache
def _control(value: float, device: torch.device) -> Tensor:
    return torch.full((), value, device=device, dtype=torch.float32)


def _make_logits(
    cells: Tensor,
    interact=_NONE,
    *,
    turn=0.0,
    fwd=0.0,
    side=0.0,
    jump=0.0,
    pitch=0.0,
    yaw=0.0,
    signal=0.0,
    signal1=None,
) -> Tensor:
    """Pack movement, aim and signal controls around the six interaction logits."""
    controls = [turn, fwd, side, jump, pitch, yaw, signal]
    if signal1 is not None:
        controls.append(signal1)
    head = torch.stack([v if isinstance(v, Tensor) else _control(v, cells.device) for v in controls])
    slots = torch.arange(6, device=cells.device)
    choices = torch.where(slots == interact, _MOVE, -_MOVE)
    return torch.cat((head[:7], choices, head[7:]))


def _aim_choice(scores: Tensor, threshold: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pick the first target in aim priority order, even if another candidate scores higher."""
    candidates = _aimable(scores.device)
    hits = scores.index_select(0, candidates) > threshold
    hit = hits.any()
    first = hits.int().argmax().reshape(1)
    index = candidates.index_select(0, first).squeeze(0)
    pitch = torch.where(hit, ((index // 3) % 3 - 1) * _MOVE, 0.0)
    yaw = torch.where(hit, (index % 3 - 1) * _MOVE, 0.0)
    return hit, pitch, yaw, torch.where(hit, index, -1)


def _move_toward(cells, index, ahead_passable, ahead_hot, climb: bool = True):
    """Movement toward one target cell; climb near ledges, turn at walls."""
    df, du, dr = index // 9 - 1, (index % 9) // 3 - 1, index % 3 - 1
    side_r = (dr > 0) & (df <= 0)
    side_l = (dr < 0) & (df <= 0)
    diag = (df > 0) & (dr != 0)
    fwd_go = ((df > 0) & ((dr == 0) | ahead_passable)) | ((df == 0) & (dr == 0))
    side = torch.where(side_r | (diag & ~ahead_passable & (dr > 0)), _MOVE, 0.0)
    side = torch.where(side_l | (diag & ~ahead_passable & (dr < 0)), -_MOVE, side)
    fwd = torch.where(fwd_go, _MOVE, 0.0)
    turn = torch.where((df < 0) & (dr == 0), _MOVE, 0.0)
    moving = (fwd != 0.0) | (side != 0.0)
    jump = torch.where((du > 0) & moving & climb, _MOVE, 0.0)
    ahead_solid = cells[22, 3] <= 0.5
    try_climb = climb & (cells[25, 3] > 0.5)
    jump = torch.where(fwd_go & ahead_solid & try_climb, _MOVE, jump)
    blocked = fwd_go & ahead_solid & ~try_climb
    turn = torch.where(blocked & (not climb), _MOVE, turn)
    side = torch.where(blocked & climb, torch.where(dr < 0, -_MOVE, _MOVE), side)
    fwd = torch.where(blocked, 0.0, fwd)
    jump = torch.where(blocked, 0.0, jump)
    turn = torch.where(ahead_hot & fwd_go & ~blocked, _MOVE, turn)
    fwd = torch.where(ahead_hot & fwd_go & ~blocked, 0.0, fwd)
    right_solid = cells[14, 3] <= 0.5
    left_solid = cells[12, 3] <= 0.5
    jump = torch.where((side > 0.0) & right_solid & (cells[17, 3] > 0.5), _MOVE, jump)
    jump = torch.where((side < 0.0) & left_solid & (cells[15, 3] > 0.5), _MOVE, jump)
    side_blocked = ((side > 0.0) & right_solid & (cells[17, 3] <= 0.5)) | (
        (side < 0.0) & left_solid & (cells[15, 3] <= 0.5)
    )
    turn = torch.where(side_blocked, _MOVE, turn)
    side = torch.where(side_blocked, 0.0, side)
    jump = torch.where(side_blocked, 0.0, jump)
    return turn, fwd, side, jump


def _stop_at_gap(logits, near_cells, key):
    """Turn where the given logits step off an edge, and turn in place of each step to the side.

    The cell below a side step can be out of view, so only the way ahead is safe to judge.
    """
    turn, fwd, side = logits[0], logits[1], logits[2]
    turn, fwd = torch.where(side != 0.0, side, turn), torch.where(side != 0.0, 0.0, fwd)
    gap = (near_cells[22, 3] > 0.9) & (near_cells[19, 3] > 0.9) & (fwd > 0.0)
    away = torch.where(rng.uniform(key) < 0.8, _MOVE, -_MOVE)
    head = torch.stack([torch.where(gap, away, turn), torch.where(gap, 0.0, fwd), torch.zeros_like(side)])
    return torch.cat((head, logits[3:]))


def _ray_move_toward(near_cells, ray_idx, ahead_passable, ahead_hot):
    """Sidestep toward wide-angle ray hits (avoiding 90-degree diagonal livelock); walk forward for centered hits."""
    pitch = ray_idx // 9
    yaw = ray_idx % 9
    dr_slot = torch.where(yaw < 4, 0, torch.where(yaw > 4, 2, 1))
    wide = (yaw <= 1) | (yaw >= 7)
    df_base = torch.where(wide, 9, 18)
    virtual_idx = df_base + pitch * 3 + dr_slot
    return _move_toward(near_cells, virtual_idx, ahead_passable, ahead_hot, climb=True)


def _steer(
    near_scores,
    far_scores,
    near_cells,
    key,
    interact: int,
    thr_near: float,
    thr_far: float,
    *,
    vision_rays: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Aim at a scored cell, else move toward the best one, else explore."""
    hit, pitch, yaw, aim_idx = _aim_choice(near_scores, thr_near)
    passable = near_cells[22, 3] > 0.5
    hot = near_cells[22, 5] > 0.4
    near_best, near_idx = near_scores.max(dim=0)
    comps_n = _move_toward(near_cells, near_idx, passable, hot)
    near_case = near_best > thr_near
    far_best, far_idx = far_scores.max(dim=0)
    comps_f = (
        _ray_move_toward(near_cells, far_idx, passable, hot)
        if vision_rays
        else _move_toward(near_cells, far_idx, passable, hot, climb=False)
    )
    far_case = (far_best > thr_far) & ~near_case
    next_key, explore_key = rng.split(key)
    u = rng.uniform(explore_key)
    zero = 0.0
    turn_e = torch.where(u < 0.12, _MOVE, torch.where(u < 0.24, -_MOVE, zero))
    fwd_e = torch.where((u >= 0.24) & (u < 0.85), _MOVE, zero)
    side_e = torch.where(u >= 0.85, torch.where(u < 0.925, _MOVE, -_MOVE), zero)
    ahead_wall = (near_cells[22, 3] <= 0.5) & (near_cells[25, 3] <= 0.5)
    blocked_e = fwd_e > 0.0
    turn_e = torch.where(hot & blocked_e, _MOVE, turn_e)
    turn_e = torch.where(ahead_wall & blocked_e, torch.where(u < 0.5, _MOVE, -_MOVE), turn_e)
    fwd_e = torch.where((hot | ahead_wall) & blocked_e, zero, fwd_e)
    comps_e = (turn_e, fwd_e, side_e, zero)

    def pick(n, f, e):
        return torch.where(hit, zero, torch.where(near_case, n, torch.where(far_case, f, e)))

    turn, fwd, side, jump = (pick(n, f, e) for n, f, e in zip(comps_n, comps_f, comps_e, strict=True))
    chosen = _make_logits(
        near_cells, torch.where(hit, interact, _NONE), turn=turn, fwd=fwd, side=side, jump=jump, pitch=pitch, yaw=yaw
    )
    return chosen, next_key, aim_idx, hit


def _seek(near_scores, far_scores, near_cells, key, interact: int, thr_near: float, thr_far: float):
    """Steer to a scored cell, or patrol in straight lines while no cell scores; return `(logits, hit)`.

    Straight lines cross a whole room on little energy, where the random walk of `_steer` stays near its start.
    A patrol also turns at liquid, so it does not wade into a pool.
    """
    logits, _key, _index, hit = _steer(near_scores, far_scores, near_cells, key, interact, thr_near, thr_far)
    found = (torch.max(near_scores) > thr_near) | (torch.max(far_scores) > thr_far)
    u = rng.uniform(rng.fold_in(key, 1))
    blocked = (near_cells[22, 3] <= 0.9) | (near_cells[22, 5] > 0.4)
    side = torch.where(u < 0.5, _MOVE, -_MOVE)
    turn = torch.where(blocked | (torch.abs(u - 0.5) < 0.02), side, 0.0)
    fwd = torch.where(blocked, 0.0, _MOVE)
    patrol = _make_logits(near_cells, turn=turn, fwd=fwd)
    return torch.where(found, logits, patrol), hit
