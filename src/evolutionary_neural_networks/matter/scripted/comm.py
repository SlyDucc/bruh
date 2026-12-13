"""Scripted scout and listener for the communication task (brief 216 slice C).

Layer 7: imports `brains.io` only and names no material. Both agents obey the
`GrowingBrain` duck interface `initialize_carry(key, obs)` /
`apply(params, carry, obs) -> (BrainAction, new_carry)` and plug into
`matter.world` under `jax.jit`/`jax.vmap` with 14 logits.
Layout (`agents/senses.py`): `spatial[:27]` reshapes to `(3, 3, 3, 10)` in
`(forward, up, right)` order; `spatial[27:]` is pooled 3x3x3 blocks.
Channels: RGB, state (solid 0, powder 1/3, liquid 2/3, gas 1), then log
density at index 5. `scalar[16]` is the first heard channel. Logits:
0 turn, 1 forward, 2 side, 3 jump, 4 pitch, 5 yaw, 6 signal channel 0,
7-12 interact over [none, eat, pick up, place, dig, push], 13 signal
channel 1; positive turn, side, and yaw mean right.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ...brains.io import BrainAction

__all__ = ["ScriptedListener", "ScriptedScout"]

_MOVE, _SCAN_FWD, _NONE, _EAT = jnp.float32(0.9), jnp.float32(0.5), -1, 1
_RED = jnp.asarray([225.0, 80.0, 70.0], dtype=jnp.float32) / 255.0
_SEEN, _SCAN_MARGIN = 0.6, 0.1  # far-block dilution caps the column sum gap near 0.2


def _make_logits(turn, fwd, side, jump, pitch, yaw, signal0, signal1, interact: int) -> jax.Array:
    head = jnp.stack([turn, fwd, side, jump, pitch, yaw, signal0])
    slot = 0 if interact < 0 else interact
    choices = jnp.full((6,), -0.9, dtype=jnp.float32).at[slot].set(0.9)
    return jnp.concatenate([head, choices, jnp.asarray([signal1], dtype=jnp.float32)])


def _target_rgb(params) -> jax.Array:
    if isinstance(params, dict) and "target_rgb" in params:
        return params["target_rgb"]
    return _RED


def _red_scores(cells: jax.Array, target: jax.Array) -> jax.Array:
    """Proximity to the red target per cell, gated to solid low-density cells."""
    dist = ((cells[:, :3] - target[None, :]) ** 2).sum(axis=-1)
    prox = jnp.exp(-4.0 * dist)
    ok = (cells[:, 3] <= 0.5) & (cells[:, 5] <= 0.4)
    return jnp.where(ok, prox, jnp.float32(-1.0))


def _side_totals(obs, target: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return `(left_max, right_max, left_sum, right_sum)` over near and far halves."""
    near = _red_scores(obs.spatial[:27], target).reshape(3, 3, 3)
    far = _red_scores(obs.spatial[27:], target).reshape(3, 3, 3)
    far = far.at[:, 0, :].set(-1.0)  # below-body far row is settling-ground noise, not a target
    left = jnp.concatenate([near[:, :, 0].reshape(-1), far[:, :, 0].reshape(-1)])
    right = jnp.concatenate([near[:, :, 2].reshape(-1), far[:, :, 2].reshape(-1)])
    positive = lambda half: jnp.maximum(half, jnp.float32(0.0))  # noqa: E731
    return left.max(), right.max(), positive(left).sum(), positive(right).sum()


class ScriptedScout:
    """Stands still and calls the side holding the red target.

    Left seen emits `(+0.9, -0.9)` on signal channels `(6, 13)`, right seen
    emits `(-0.9, +0.9)`, neither seen emits `(0, 0)`. `flip=True` negates
    both channels (the code-flip probe knob, mail 218.2).
    """

    def __init__(self, flip: bool = False):
        self.flip = bool(flip)

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        """Emit the two-channel call for the side with the red target."""
        left_max, right_max, left_sum, right_sum = _side_totals(obs, _target_rgb(params))
        see_left = ((left_max > _SEEN) & (left_max > right_max + 0.05)) | (left_sum > right_sum + _SCAN_MARGIN)
        see_right = ((right_max > _SEEN) & (right_max > left_max + 0.05)) | (right_sum > left_sum + _SCAN_MARGIN)
        emit_left = see_left & (~see_right | (left_sum >= right_sum))
        emit_right = see_right & (~see_left | (right_sum > left_sum))
        sign = jnp.float32(-1.0) if self.flip else jnp.float32(1.0)
        zero = jnp.float32(0.0)
        ch0 = jnp.where(emit_left, _MOVE * sign, jnp.where(emit_right, -_MOVE * sign, zero))
        ch1 = jnp.where(emit_left, -_MOVE * sign, jnp.where(emit_right, _MOVE * sign, zero))
        logits = _make_logits(zero, zero, zero, zero, zero, zero, ch0, ch1, _NONE)
        return BrainAction(logits=logits), carry

    def default_params(self) -> dict:
        return {"target_rgb": _RED}


class ScriptedListener:
    """Steers by the heard sign, then chases and eats the red target.

    Heard channel 0 above `0.1` strafes right, below `-0.1` strafes
    left (the facings oppose, so the scout's left call is the
    listener's right), and near zero keeps the side latched in the
    carry (drawn 50/50 from the carry key on the first step). Strafing
    toward the chosen side stays dominant over a half-strength forward
    logit until the opening is ahead, then forward takes over. A red
    target in the near patch overrides steering: distant targets are
    approached, and an aimable target (beside, above, below, or one
    cell ahead) is aimed at and eaten.
    """

    def initialize_carry(self, key, obs=None):
        return {"key": key, "side": jnp.zeros((), jnp.int32)}

    def apply(self, params, carry, obs):
        """Move by the heard sign unless a red target is in the near patch."""
        near_scores = _red_scores(obs.spatial[:27], _target_rgb(params))
        best = jnp.argmax(near_scores)
        df, du, dr = best // 9 - 1, (best % 9) // 3 - 1, best % 3 - 1
        seen = near_scores[best] > _SEEN
        aimable = ((df == 0) & ((du != 0) | (dr != 0))) | ((df > 0) & (du == 0) & (dr == 0))
        eat_now = seen & aimable
        chase = seen & ~eat_now
        ahead_passable = obs.spatial[22, 3] > 0.5
        chase_side = jnp.where(dr > 0, _MOVE, jnp.where(dr < 0, -_MOVE, jnp.float32(0.0)))
        chase_fwd = jnp.where(
            ((df > 0) & ((dr == 0) | ahead_passable)) | ((df == 0) & (dr == 0)), _MOVE, jnp.float32(0.0)
        )
        chase_turn = jnp.where(chase & (df < 0) & (dr == 0), _MOVE, jnp.float32(0.0))
        chase_jump = jnp.where((du > 0) & ~ahead_passable, _MOVE, jnp.float32(0.0))

        heard = obs.scalar[16]
        next_key, draw_key = jax.random.split(carry["key"])
        drawn = jnp.where(jax.random.uniform(draw_key) < 0.5, jnp.int32(-1), jnp.int32(1))
        latched = carry["side"]
        want = jnp.where(
            heard > 0.1,
            jnp.int32(1),
            jnp.where(heard < -0.1, jnp.int32(-1), jnp.where(latched != 0, latched, drawn)),
        )
        opening_ahead = (obs.spatial[22, 3] > 0.5) & ahead_passable
        nav_fwd = jnp.where(opening_ahead, _MOVE, _SCAN_FWD)
        nav_side = jnp.where(opening_ahead, jnp.float32(0.0), want.astype(jnp.float32) * _MOVE)

        zero = jnp.float32(0.0)
        ahead_solid = obs.spatial[22, 3] <= 0.5
        step_up = ahead_solid & (obs.spatial[25, 3] > 0.5)
        side_step = ahead_solid & (
            ((want > 0) & (obs.spatial[14, 3] <= 0.5) & (obs.spatial[17, 3] > 0.5))
            | ((want < 0) & (obs.spatial[12, 3] <= 0.5) & (obs.spatial[15, 3] > 0.5))
        )
        nav_fwd = jnp.where(step_up, _MOVE, nav_fwd)
        nav_side = jnp.where(step_up, zero, nav_side)
        nav_jump = jnp.where(step_up | side_step, _MOVE, zero)
        fwd = jnp.where(chase, chase_fwd, nav_fwd)
        side = jnp.where(chase & (chase_fwd > 0.0), zero, jnp.where(chase, chase_side, nav_side))
        jump = jnp.where(chase, chase_jump, nav_jump)
        move_logits = _make_logits(chase_turn, fwd, side, jump, zero, zero, zero, zero, _NONE)
        pitch = jnp.where(du > 0, _MOVE, jnp.where(du < 0, -_MOVE, zero))
        yaw = jnp.where(dr > 0, _MOVE, jnp.where(dr < 0, -_MOVE, zero))
        eat_logits = _make_logits(zero, zero, zero, zero, pitch, yaw, zero, zero, _EAT)
        logits = jnp.where(eat_now, eat_logits, move_logits)
        new_carry = {"key": next_key, "side": want.astype(jnp.int32)}
        return BrainAction(logits=logits), new_carry

    def default_params(self) -> dict:
        return {"target_rgb": _RED}
