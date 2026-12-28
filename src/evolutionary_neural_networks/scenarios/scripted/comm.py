"""Scripted scout, listener and signal-blind peeker for the communication task.

These agents use the sensor layout in `scripted/agents.py`. Spatial channels 4 and 5 give log density
and temperature. The first heard signal is `scalar[16]`. Two-channel communication adds a second signal
at logit 13 while keeping the first at logit 6 and the interactions at logits 7 through 12.
"""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.tensors import updated

from ...brains.io import BrainAction
from .agents import _EAT, _default_rgb, _palette
from .steering import _MOVE, _make_logits

__all__ = ["ScriptedListener", "ScriptedPeeker", "ScriptedScout"]

_SCAN_FWD = 0.5
_SEEN = 0.6
# A four-column band dilutes the weaker fruit cue to 0.019 in test_only_the_signal_beats_a_random_choice.
_SCAN_MARGIN = 0.01


def _target_rgb(params, device: torch.device) -> Tensor:
    if isinstance(params, dict) and "target_rgb" in params:
        return params["target_rgb"]
    return _palette(device)[0]


def _red_scores(cells: Tensor, target: Tensor) -> Tensor:
    """Score red targets in cool solids and powders."""
    dist = ((cells[:, :3] - target[None, :]) ** 2).sum(dim=-1)
    prox = torch.exp(-4.0 * dist)
    ok = (cells[:, 3] <= 0.5) & (cells[:, 5] <= 0.4)
    return torch.where(ok, prox, -1.0)


def _side_redness(obs, target: Tensor) -> tuple[Tensor, Tensor]:
    """Return the summed `(left, right)` color along the hue of the target, over near and far halves.

    Gray rock and glass have no hue, so only the target in a pooled block counts, not the walls around it.
    """
    hue = target - target.mean()
    red = (obs.spatial[:, :3] @ (hue / torch.linalg.norm(hue))).clamp_min(0.0).reshape(2, 3, 3, 3)
    # Ignore settling ground in the far row below the body.
    red[1, :, 0, :] = 0.0
    return red[..., 0].sum(), red[..., 2].sum()


class ScriptedScout:
    """Stands still and calls the side holding the red target.

    Left seen emits `(+0.9, -0.9)` on signal channels `(6, 13)`, right seen
    emits `(-0.9, +0.9)`, neither seen emits `(0, 0)`. `flip=True` negates
    both channels (the code-flip probe knob).
    """

    def __init__(self, flip: bool = False):
        self.flip = bool(flip)

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        """Emit the two-channel call for the side with the red target."""
        left, right = _side_redness(obs, _target_rgb(params, obs.spatial.device))
        emit_left, emit_right = left > right + _SCAN_MARGIN, right > left + _SCAN_MARGIN
        sign = -1.0 if self.flip else 1.0
        zero = 0.0
        ch0 = torch.where(emit_left, _MOVE * sign, torch.where(emit_right, -_MOVE * sign, zero))
        ch1 = torch.where(emit_left, -_MOVE * sign, torch.where(emit_right, _MOVE * sign, zero))
        logits = _make_logits(obs.spatial, signal=ch0, signal1=ch1)
        return BrainAction(logits=logits), carry

    def default_params(self) -> dict:
        return {"target_rgb": _default_rgb()[0]}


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
        return {"key": key, "side": key.new_zeros((), dtype=torch.int32)}

    def apply(self, params, carry, obs):
        """Move by the heard sign unless a red target is in the near patch."""
        near_scores = _red_scores(obs.spatial[:27], _target_rgb(params, obs.spatial.device))
        score, best = near_scores.max(dim=0)
        df, du, dr = best // 9 - 1, (best % 9) // 3 - 1, best % 3 - 1
        seen = score > _SEEN
        aimable = ((df == 0) & ((du != 0) | (dr != 0))) | ((df > 0) & (du == 0) & (dr == 0))
        eat_now = seen & aimable
        chase = seen & ~eat_now
        ahead_passable = obs.spatial[22, 3] > 0.5
        chase_side = torch.where(dr > 0, _MOVE, torch.where(dr < 0, -_MOVE, 0.0))
        chase_fwd = torch.where(((df > 0) & ((dr == 0) | ahead_passable)) | ((df == 0) & (dr == 0)), _MOVE, 0.0)
        chase_turn = torch.where(chase & (df < 0) & (dr == 0), _MOVE, 0.0)
        chase_jump = torch.where((du > 0) & ~ahead_passable, _MOVE, 0.0)

        heard = obs.scalar[16]
        next_key, draw_key = rng.split(carry["key"])
        drawn = torch.where(rng.uniform(draw_key) < 0.5, -1, 1)
        latched = carry["side"]
        want = torch.where(
            heard > 0.1,
            1,
            torch.where(heard < -0.1, -1, torch.where(latched != 0, latched, drawn)),
        )
        nav_fwd = torch.where(ahead_passable, _MOVE, _SCAN_FWD)
        nav_side = torch.where(ahead_passable, 0.0, want.float() * _MOVE)

        zero = 0.0
        ahead_solid = obs.spatial[22, 3] <= 0.5
        step_up = ahead_solid & (obs.spatial[25, 3] > 0.5)
        side_step = ahead_solid & (
            ((want > 0) & (obs.spatial[14, 3] <= 0.5) & (obs.spatial[17, 3] > 0.5))
            | ((want < 0) & (obs.spatial[12, 3] <= 0.5) & (obs.spatial[15, 3] > 0.5))
        )
        # In a corner with no fruit in reach, one step back out brings the next column into the near patch.
        walled = torch.where(want > 0, obs.spatial[14, 3] <= 0.5, obs.spatial[12, 3] <= 0.5)
        nav_side = torch.where(ahead_solid & walled & ~side_step, -nav_side, nav_side)
        nav_fwd = torch.where(step_up, _MOVE, nav_fwd)
        nav_side = torch.where(step_up, zero, nav_side)
        nav_jump = torch.where(step_up | side_step, _MOVE, zero)
        fwd = torch.where(chase, chase_fwd, nav_fwd)
        side = torch.where(chase & (chase_fwd > 0.0), zero, torch.where(chase, chase_side, nav_side))
        jump = torch.where(chase, chase_jump, nav_jump)
        move_logits = _make_logits(obs.spatial, turn=chase_turn, fwd=fwd, side=side, jump=jump, signal1=0.0)
        pitch = torch.where(du > 0, _MOVE, torch.where(du < 0, -_MOVE, zero))
        yaw = torch.where(dr > 0, _MOVE, torch.where(dr < 0, -_MOVE, zero))
        eat_logits = _make_logits(obs.spatial, _EAT, pitch=pitch, yaw=yaw, signal1=0.0)
        logits = torch.where(eat_now, eat_logits, move_logits)
        new_carry = {"key": next_key, "side": want.int()}
        return BrainAction(logits=logits), new_carry

    def default_params(self) -> dict:
        return {"target_rgb": _default_rgb()[0]}


class ScriptedPeeker(ScriptedListener):
    """Ignores the signal and looks for the red target from a doorway before it enters.

    With no red in view it backs out and looks in at the other doorway. After two empty looks it enters.
    A task that needs the signal pays this agent no more than a random choice of side.
    """

    def initialize_carry(self, key, obs=None):
        """Add the empty looks so far and the steps left of the move to the other doorway."""
        zero = key.new_zeros((), dtype=torch.int32)
        return {**super().initialize_carry(key, obs), "looks": zero, "leaving": zero}

    def apply(self, params, carry, obs):
        """Act as the listener does without a signal, except while looking in or changing doorways."""
        deaf = obs.replace(scalar=updated(obs.scalar, slice(16, None), 0.0))
        solid = obs.spatial[:27, 3] <= 0.5
        # Floor below, free cells ahead and ahead-below, and a door post on one side.
        doorway = solid[10] & ~solid[22] & ~solid[19] & (solid[12] | solid[14])
        red = _red_scores(obs.spatial[27:], _target_rgb(params, obs.spatial.device)).max() > _SEEN
        looking = doorway & (carry["leaving"] == 0)
        leave = looking & ~red & (carry["looks"] < 2)
        side = torch.where(leave, -carry["side"], carry["side"])
        action, moved = super().apply(params, {"key": carry["key"], "side": side}, deaf)

        back = _make_logits(obs.spatial, fwd=-_MOVE, signal1=0.0)
        strafe = _make_logits(obs.spatial, side=moved["side"] * _MOVE, signal1=0.0)
        # The strafe has to clear the doorway just left, which is two cells wide.
        logits = torch.where(leave, back, torch.where(carry["leaving"] > 0, strafe, action.logits))
        looks = torch.where(leave, carry["looks"] + 1, torch.where(looking, 0, carry["looks"]))
        leaving = torch.where(leave, 2, (carry["leaving"] - 1).clamp_min(0))
        return BrainAction(logits=logits), {**moved, "looks": looks, "leaving": leaving}
