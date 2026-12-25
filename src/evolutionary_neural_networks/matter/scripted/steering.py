"""Steering for scripted agents: action logits, aiming at a cell, and movement toward a target (ADR 0012, section 9).

Layer 7, inside the `scripted` package. Names no material and imports no project module.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

_MOVE, _NONE = jnp.float32(0.9), -1
_AIMABLE = (
    (22, 0, 0),
    (14, 0, 1),
    (12, 0, -1),
    (16, 1, 0),
    (10, -1, 0),
    (17, 1, 1),
    (15, 1, -1),
    (11, -1, 1),
    (9, -1, -1),
)


def _make_logits(turn, fwd, side, jump, pitch, yaw, signal, interact: int) -> jax.Array:
    head = jnp.stack([turn, fwd, side, jump, pitch, yaw, signal])
    slot = 0 if interact < 0 else interact
    choices = jnp.full((6,), -0.9, dtype=jnp.float32).at[slot].set(0.9)
    return jnp.concatenate([head, choices])


def _aim_choice(scores: jax.Array, threshold: float) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    hit = jnp.zeros((), dtype=jnp.bool_)
    pitch = jnp.zeros((), dtype=jnp.float32)
    yaw = jnp.zeros((), dtype=jnp.float32)
    index = jnp.full((), -1, dtype=jnp.int32)
    for idx, p_units, y_units in reversed(_AIMABLE):
        found = scores[idx] > threshold
        pitch = jnp.where(found, jnp.float32(p_units) * _MOVE, pitch)
        yaw = jnp.where(found, jnp.float32(y_units) * _MOVE, yaw)
        index = jnp.where(found, jnp.int32(idx), index)
        hit = hit | found
    return hit, pitch, yaw, index


def _move_toward(cells, index, ahead_passable, ahead_hot, climb: bool = True):
    """Movement toward one target cell; climb near ledges, turn at walls."""
    df, du, dr = index // 9 - 1, (index % 9) // 3 - 1, index % 3 - 1
    side_r = (dr > 0) & (df <= 0)
    side_l = (dr < 0) & (df <= 0)
    diag = (df > 0) & (dr != 0)
    fwd_go = ((df > 0) & ((dr == 0) | ahead_passable)) | ((df == 0) & (dr == 0))
    side = jnp.where(side_r | (diag & ~ahead_passable & (dr > 0)), _MOVE, jnp.float32(0.0))
    side = jnp.where(side_l | (diag & ~ahead_passable & (dr < 0)), -_MOVE, side)
    fwd = jnp.where(fwd_go, _MOVE, jnp.float32(0.0))
    turn = jnp.where((df < 0) & (dr == 0), _MOVE, jnp.float32(0.0))
    moving = (fwd != 0.0) | (side != 0.0)
    jump = jnp.where((du > 0) & moving & climb, _MOVE, jnp.float32(0.0))
    ahead_solid = cells[22, 3] <= 0.5
    try_climb = climb & (cells[25, 3] > 0.5)
    jump = jnp.where(fwd_go & ahead_solid & try_climb, _MOVE, jump)
    blocked = fwd_go & ahead_solid & ~try_climb
    turn = jnp.where(blocked & (not climb), _MOVE, turn)
    side = jnp.where(blocked & climb, jnp.where(dr < 0, -_MOVE, _MOVE), side)
    fwd = jnp.where(blocked, jnp.float32(0.0), fwd)
    jump = jnp.where(blocked, jnp.float32(0.0), jump)
    turn = jnp.where(ahead_hot & fwd_go & ~blocked, _MOVE, turn)
    fwd = jnp.where(ahead_hot & fwd_go & ~blocked, jnp.float32(0.0), fwd)
    right_solid = cells[14, 3] <= 0.5
    left_solid = cells[12, 3] <= 0.5
    jump = jnp.where((side > 0.0) & right_solid & (cells[17, 3] > 0.5), _MOVE, jump)
    jump = jnp.where((side < 0.0) & left_solid & (cells[15, 3] > 0.5), _MOVE, jump)
    side_blocked = ((side > 0.0) & right_solid & (cells[17, 3] <= 0.5)) | (
        (side < 0.0) & left_solid & (cells[15, 3] <= 0.5)
    )
    turn = jnp.where(side_blocked, _MOVE, turn)
    side = jnp.where(side_blocked, jnp.float32(0.0), side)
    jump = jnp.where(side_blocked, jnp.float32(0.0), jump)
    return turn, fwd, side, jump


def _stop_at_gap(logits, near_cells, key):
    """Turn where the given logits step off an edge, and turn in place of each step to the side.

    The cell below a side step can be out of view, so only the way ahead is safe to judge.
    """
    turn, fwd, side = logits[0], logits[1], logits[2]
    turn, fwd = jnp.where(side != 0.0, side, turn), jnp.where(side != 0.0, 0.0, fwd)
    gap = (near_cells[22, 3] > 0.9) & (near_cells[19, 3] > 0.9) & (fwd > 0.0)
    away = jnp.where(jax.random.uniform(key) < 0.8, _MOVE, -_MOVE)
    return logits.at[:3].set(jnp.stack([jnp.where(gap, away, turn), jnp.where(gap, 0.0, fwd), jnp.float32(0.0)]))


def _ray_move_toward(near_cells, ray_idx, ahead_passable, ahead_hot):
    """Sidestep toward wide-angle ray hits (avoiding 90-degree diagonal livelock); walk forward for centered hits."""
    pitch = ray_idx // 9
    yaw = ray_idx % 9
    dr_slot = jnp.where(yaw < 4, 0, jnp.where(yaw > 4, 2, 1))
    wide = (yaw <= 1) | (yaw >= 7)
    df_base = jnp.where(wide, 9, 18)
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Aim at a scored cell, else move toward the best one, else explore."""
    hit, pitch, yaw, aim_idx = _aim_choice(near_scores, thr_near)
    passable = near_cells[22, 3] > 0.5
    hot = near_cells[22, 5] > 0.4
    near_idx = jnp.argmax(near_scores)
    comps_n = _move_toward(near_cells, near_idx, passable, hot)
    near_case = near_scores[near_idx] > thr_near
    far_idx = jnp.argmax(far_scores)
    comps_f = (
        _ray_move_toward(near_cells, far_idx, passable, hot)
        if vision_rays
        else _move_toward(near_cells, far_idx, passable, hot, climb=False)
    )
    far_case = (far_scores[far_idx] > thr_far) & ~near_case
    next_key, explore_key = jax.random.split(key)
    u = jax.random.uniform(explore_key)
    zero = jnp.float32(0.0)
    turn_e = jnp.where(u < 0.12, _MOVE, jnp.where(u < 0.24, -_MOVE, zero))
    fwd_e = jnp.where((u >= 0.24) & (u < 0.85), _MOVE, zero)
    side_e = jnp.where(u >= 0.85, jnp.where(u < 0.925, _MOVE, -_MOVE), zero)
    ahead_wall = (near_cells[22, 3] <= 0.5) & (near_cells[25, 3] <= 0.5)
    blocked_e = fwd_e > 0.0
    turn_e = jnp.where(hot & blocked_e, _MOVE, turn_e)
    turn_e = jnp.where(ahead_wall & blocked_e, jnp.where(u < 0.5, _MOVE, -_MOVE), turn_e)
    fwd_e = jnp.where((hot | ahead_wall) & blocked_e, zero, fwd_e)
    comps_e = (turn_e, fwd_e, side_e, zero)
    pick = lambda n, f, e: jnp.where(hit, zero, jnp.where(near_case, n, jnp.where(far_case, f, e)))  # noqa: E731
    turn, fwd, side, jump = (pick(n, f, e) for n, f, e in zip(comps_n, comps_f, comps_e, strict=True))
    pitch = jnp.where(hit, pitch, zero)
    yaw = jnp.where(hit, yaw, zero)
    chosen = _make_logits(turn, fwd, side, jump, pitch, yaw, zero, interact)
    plain = _make_logits(turn, fwd, side, jump, pitch, yaw, zero, _NONE)
    return jnp.where(hit, chosen, plain), next_key, aim_idx, hit


def _seek(near_scores, far_scores, near_cells, key, interact: int, thr_near: float, thr_far: float):
    """Steer to a scored cell, or patrol in straight lines while no cell scores; return `(logits, hit)`.

    Straight lines cross a whole room on little energy, where the random walk of `_steer` stays near its start.
    A patrol also turns at liquid, so it does not wade into a pool.
    """
    logits, _key, _index, hit = _steer(near_scores, far_scores, near_cells, key, interact, thr_near, thr_far)
    found = (jnp.max(near_scores) > thr_near) | (jnp.max(far_scores) > thr_far)
    u = jax.random.uniform(jax.random.fold_in(key, 1))
    blocked = (near_cells[22, 3] <= 0.9) | (near_cells[22, 5] > 0.4)
    side = jnp.where(u < 0.5, _MOVE, -_MOVE)
    turn = jnp.where(blocked | (jnp.abs(u - 0.5) < 0.02), side, jnp.float32(0.0))
    fwd = jnp.where(blocked, jnp.float32(0.0), _MOVE)
    patrol = _make_logits(turn, fwd, 0.0, 0.0, 0.0, 0.0, 0.0, _NONE)
    return jnp.where(found, logits, patrol), hit
