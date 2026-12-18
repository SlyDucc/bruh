"""Observation scoring and steering primitives for scripted agents (ADR 0012, section 9).

Layer 7, inside the `scripted` package: pure JAX scoring, aiming, and movement helpers over the sense patch
layout that `agents.py` and `build.py` compose into agents. Names no material and imports no project module.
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
_LIQUID_STATE, _POWDER_STATE = jnp.float32(2.0 / 3.0), jnp.float32(1.0 / 3.0)


def _make_logits(turn, fwd, side, jump, pitch, yaw, signal, interact: int) -> jax.Array:
    head = jnp.stack([turn, fwd, side, jump, pitch, yaw, signal])
    slot = 0 if interact < 0 else interact
    choices = jnp.full((6,), -0.9, dtype=jnp.float32).at[slot].set(0.9)
    return jnp.concatenate([head, choices])


def _patches(obs) -> tuple[jax.Array, jax.Array]:
    return obs.spatial[:27], obs.spatial[27:]


def _edible_scores(
    cells: jax.Array, protos: jax.Array, far: bool = False, *, rays: bool = False, sharp: bool = False
) -> jax.Array:
    rgb = cells[:, :3]
    dist = ((rgb[:, None, :] - protos[None, :, :]) ** 2).sum(axis=-1)
    sharpness = 16.0 if (rays or sharp) else 4.0
    prox = jnp.exp(-sharpness * dist.min(axis=1))
    ok = ((cells[:, 3] < 0.98) if far else (cells[:, 3] <= 0.5)) & (cells[:, 5] <= 0.4)
    if rays:
        ok = ok & (cells[:, 7] > 0.0)
    return jnp.where(ok, prox + 0.25 * cells[:, 7], jnp.float32(-1.0))


def _liquid_mask(cells: jax.Array) -> jax.Array:
    return (jnp.abs(cells[:, 3] - _LIQUID_STATE) < 0.1) & (cells[:, 2] > cells[:, 0] + 0.15)


def _powder_mask(cells: jax.Array) -> jax.Array:
    return jnp.abs(cells[:, 3] - _POWDER_STATE) < 0.09


def _neighbor_count(mask27: jax.Array) -> jax.Array:
    grid = mask27.reshape(3, 3, 3).astype(jnp.float32)
    pad = jnp.pad(grid, 1)
    total = pad[:-2, 1:-1, 1:-1] + pad[2:, 1:-1, 1:-1] + pad[1:-1, :-2, 1:-1]
    total = total + pad[1:-1, 2:, 1:-1] + pad[1:-1, 1:-1, :-2] + pad[1:-1, 1:-1, 2:]
    return total.reshape(27)


def _berm_candidates(cells: jax.Array, far_liquid_max: jax.Array) -> jax.Array:
    """Score aimable body-level cells (22, 14, 12) that are cool powder berm."""
    side = jnp.any(jnp.asarray([22, 14, 12])[:, None] == jnp.arange(27)[None, :], axis=0)
    cand = _powder_mask(cells) & (cells[:, 5] <= 0.4)
    cand = cand & ((_neighbor_count(_liquid_mask(cells)) > 0) | (far_liquid_max > 0.22))
    return jnp.where(side & cand, jnp.float32(1.0), jnp.float32(-1.0))


def _seed_scores(cells: jax.Array) -> jax.Array:
    ok = _powder_mask(cells) & (cells[:, 5] <= 0.4)
    golden = (cells[:, 0] - cells[:, 2]) + (cells[:, 1] - cells[:, 2]) - 1.5 * cells[:, 2]
    return jnp.where(ok, golden, jnp.float32(-1.0))


def _dilate26(mask27: jax.Array) -> jax.Array:
    """Dilate a 27-cell mask to all 26 neighbors via the 27 shifted padded views."""
    pad = jnp.pad(mask27.reshape(3, 3, 3).astype(jnp.int32), 1)
    count = sum(pad[i : i + 3, j : j + 3, k : k + 3] for i in range(3) for j in range(3) for k in range(3))
    return (count > 0).reshape(27)


def _far_seed_scores(cells: jax.Array) -> jax.Array:
    """Warm body-level (du == 0) far blocks only; underground blocks never score."""
    body_level = ((jnp.arange(27) % 9) // 3) == 1
    ok = body_level & (cells[:, 3] < 0.98) & (cells[:, 5] <= 0.4)
    return jnp.where(ok, cells[:, 0] + cells[:, 1] - 2.0 * cells[:, 2], jnp.float32(-1.0))


def _place_scores(cells: jax.Array) -> jax.Array:
    """Plant cells: air above powder, diagonally wetted only."""
    below_powder = (
        jnp.zeros((3, 3, 3), dtype=jnp.bool_).at[:, 1:, :].set(_powder_mask(cells).reshape(3, 3, 3)[:, :-1, :])
    )
    airlike = (cells[:, 3] > 0.9) & (cells[:, 5] < 0.2)
    liquid = _liquid_mask(cells)
    cand = airlike & _dilate26(liquid) & (_neighbor_count(liquid) == 0) & below_powder.reshape(27)
    return jnp.where(cand, jnp.float32(1.0), jnp.float32(-1.0))


def _far_liquid_scores(cells: jax.Array) -> jax.Array:
    blue = cells[:, 2] - cells[:, 0]
    return jnp.where((cells[:, 3] < 0.92) & (blue > 0.22), blue, jnp.float32(-1.0))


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


def _ray_move_toward(near_cells, ray_idx, ahead_passable, ahead_hot):
    """Turn toward peripheral ray hits; otherwise walk and climb toward the ray direction."""
    pitch = ray_idx // 9
    yaw = ray_idx % 9
    dr_slot = jnp.where(yaw < 4, 0, jnp.where(yaw > 4, 2, 1))
    virtual_idx = 18 + pitch * 3 + dr_slot
    walk = _move_toward(near_cells, virtual_idx, ahead_passable, ahead_hot, climb=True)
    zero = jnp.float32(0.0)
    periph_left = yaw <= 1
    periph_right = yaw >= 7
    turn = jnp.where(periph_left, -_MOVE, jnp.where(periph_right, _MOVE, walk[0]))
    stop_periph = periph_left | periph_right
    fwd = jnp.where(stop_periph, zero, walk[1])
    side = jnp.where(stop_periph, zero, walk[2])
    jump = jnp.where(stop_periph, zero, walk[3])
    return turn, fwd, side, jump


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
