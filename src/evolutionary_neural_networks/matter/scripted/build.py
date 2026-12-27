"""Scripted building agents: the dam builder and the step builder.

Layer 7, inside the `scripted` package: names no material and obeys the `GrowingBrain` duck interface
`initialize_carry(key, obs)` / `apply(params, carry, obs)`. Both agents expect a multi-slot inventory
(`BodyConfig(inventory_size=4)` for the gates); with one slot they carry a single brick per trip.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.functional import pad

from .agents import _EAT, _PICK_UP, _PLACE, _base_action, _default_rgb, _palette, _params_or_default
from .scoring import _brick_scores, _food_scores, _patches
from .steering import _NONE, _make_logits, _seek, _steer

__all__ = ["DamBuilder", "StepBuilder"]

_COLLECT, _SEAL, _HARVEST = 0, 1, 2
_STEP_PLACE, _CLIMB_AND_EAT = 1, 2


def _solid_grid(cells: Tensor) -> Tensor:
    """Flag solids as a `(3, 3, 3)` grid. A hidden cell reads zero in every channel, so a solid also needs density."""
    return ((cells[:, 3] < 0.1) & (cells[:, 4] > 0.0)).reshape(3, 3, 3)


def _breach_scores(cells: Tensor) -> Tensor:
    """Score body-level open cells with solid above and below: a gap in a wall, not open floor.

    Water in the gap counts, because it moves on and leaves room for a brick. The body's own cell does not count.
    """
    solid = _solid_grid(cells)
    is_open = ((cells[:, 3] >= 0.1) & (cells[:, 5] <= 0.4)).reshape(3, 3, 3)[:, 1]
    gap = is_open & solid[:, 0] & solid[:, 2]
    gap[1, 1].fill_(False)
    return torch.where(pad(gap[:, None], (0, 0, 1, 1)).reshape(27), 1.0, -1.0)


def _in_wall(cells: Tensor) -> Tensor:
    """Flag body-level cells with solid above. The cell itself hides what is below it."""
    return pad(_solid_grid(cells)[:, 2:3], (0, 0, 1, 1)).reshape(27)


class DamBuilder:
    """Three-phase builder: collect bricks, seal the breach, harvest."""

    def initialize_carry(self, key, obs=None):
        return {
            "phase": key.new_zeros((), dtype=torch.int32),
            "timer": key.new_zeros((), dtype=torch.int32),
            "key": key,
            "laid": key.new_zeros((), dtype=torch.int32),
            "fill": key.new_zeros((), dtype=torch.float32),
        }

    def apply(self, params, carry, obs):
        """Steer by phase: gather bricks, place them in the breach, eat."""
        params = _params_or_default(params, self, obs.spatial.device)
        near_cells, far_cells = _patches(obs)
        key = carry["key"]
        phase = carry["phase"]
        timer = carry["timer"]
        fill = obs.scalar[8]
        # Bricks leave the hand only into the breach. After the first one, leave bricks in walls alone: they may be the
        # dam. Far blocks near them show the same bricks again, so ignore those too.
        laid = carry["laid"] + (fill < carry["fill"] - 0.01)
        bricks = _brick_scores(near_cells)
        fixed = (laid > 0) & (bricks > 0.15) & _in_wall(near_cells)
        loose = torch.where(fixed, -1.0, bricks)
        far_bricks = torch.where(torch.any(fixed), -1.0, _brick_scores(far_cells, far=True))
        collect, next_key, _i, _a = _steer(loose, far_bricks, near_cells, key, _PICK_UP, 0.15, 0.15)
        # Pooled far blocks cannot tell the breach from the pit edge, so patrol until the breach is near.
        gaps = _breach_scores(near_cells)
        seal, _hit = _seek(gaps, near_cells.new_full((27,), -1.0), near_cells, key, _PLACE, 0.5, 0.5)
        # Water leaves at every step, so a brick in hand goes into the breach before the next brick is fetched.
        collect = torch.where((fill > 0.05) & (torch.max(gaps) > 0.5), seal, collect)
        seed_proto = params["seed_rgb"] if "seed_rgb" in params else _palette(near_cells.device)[2]
        early = torch.cat([params["target_rgb"][:1], seed_proto[None, :]], dim=0)
        late = torch.cat([params["target_rgb"], seed_proto[None, :]], dim=0)
        food_n = torch.where(timer > 220, _food_scores(near_cells, late), _food_scores(near_cells, early))
        food_f = torch.where(
            timer > 220, _food_scores(far_cells, late, far=True), _food_scores(far_cells, early, far=True)
        )
        harvest, _key, _i3, _a3 = _steer(food_n, food_f, near_cells, key, _EAT, 0.65, 0.65)
        logits = torch.where(phase == _COLLECT, collect, torch.where(phase == _SEAL, seal, harvest))
        to_seal = (phase == _COLLECT) & ((fill >= 0.45) | (timer > 300))
        # Two bricks fill the widest breach.
        sealed = (laid >= 2) | ((phase == _SEAL) & (((fill < 0.05) & (timer > 0)) | (timer > 120)))
        to_harvest = (phase != _HARVEST) & sealed
        new_phase = torch.where(to_harvest, _HARVEST, torch.where(to_seal, _SEAL, phase))
        new_timer = torch.where(new_phase != phase, 0, timer + 1)
        new_carry = {"phase": new_phase, "timer": new_timer, "key": next_key, "laid": laid, "fill": fill}
        return _base_action(logits, obs), new_carry

    def default_params(self) -> dict:
        """Return red and green food prototypes, plus the seed prototype."""
        rgb = _default_rgb()
        return {"target_rgb": rgb[:2], "seed_rgb": rgb[2]}


def _wall_scores(cells: Tensor, far: bool = False) -> Tensor:
    """Score bright neutral-gray solids in the upper rows (a tall wall)."""
    red, green, blue = cells[:, 0], cells[:, 1], cells[:, 2]
    gray = (torch.abs(red - green) < 0.08) & (torch.abs(green - blue) < 0.08) & (red > 0.35) & (red < 0.72)
    solid = (cells[:, 3] < 0.5) if far else (cells[:, 3] < 0.1)
    upper = ((torch.arange(27, device=cells.device) % 9) // 3) >= 1
    return torch.where(gray & solid & upper, 1.0, -1.0)


def _airlike(cells: Tensor) -> Tensor:
    """Flag empty cells: gas state and no heat shimmer."""
    return (cells[:, 3] > 0.9) & (cells[:, 5] <= 0.4)


def _phase_action(near_cells, far_cells, params, key, brick_n, air, ahead_wall, has_brick, second_done):
    """Return the climb-phase logits and the second-brick trigger for one step."""
    edible_n = _food_scores(near_cells, params["target_rgb"])
    edible_f = _food_scores(far_cells, params["target_rgb"], far=True)
    edible_logits, k3, _i3, hit_e = _steer(edible_n, edible_f, near_cells, key, _EAT, 0.65, 0.65)
    near_edible = edible_n.max() > 0.65
    # Explicit step-up geometry: climb a brick or wall directly ahead when
    # the cell above it is clear, else a brick beside the body likewise.
    step = 0.9
    fwd_step = _make_logits(near_cells, fwd=step, jump=step)
    right_step = _make_logits(near_cells, side=step, jump=step)
    left_step = _make_logits(near_cells, side=-step, jump=step)
    climb_fwd = ((brick_n[22] > 0.15) | ahead_wall) & air[25]
    climb_right = (brick_n[14] > 0.15) & air[17]
    climb_left = (brick_n[12] > 0.15) & air[15]
    climb_move = torch.where(
        climb_fwd, fwd_step, torch.where(climb_right, right_step, torch.where(climb_left, left_step, edible_logits))
    )
    climb_phase = torch.where(hit_e | near_edible, edible_logits, climb_move)
    second_trig = has_brick & (brick_n[10] > 0.15) & ahead_wall & (air[14] | air[12]) & ~second_done
    second_yaw = torch.where(air[14], 0.9, -0.9)
    second_logits = _make_logits(near_cells, _PLACE, yaw=second_yaw)
    climb_phase = torch.where(second_trig, second_logits, climb_phase)
    return climb_phase, second_trig, k3


class StepBuilder:
    """Three-phase step builder: collect, place a step, climb and eat.

    Collect grabs terracotta bricks until the inventory is at least
    half full. Place steers to the gray wall and puts a brick in
    the clear cell beside it (sideways when facing the wall, ahead
    when walking beside it). Climb steers onto the placed brick
    with climbing enabled, optionally stacks a second brick from
    atop the first, then eats the red fruit on top.
    """

    def initialize_carry(self, key, obs=None):
        return {
            "phase": key.new_zeros((), dtype=torch.int32),
            "timer": key.new_zeros((), dtype=torch.int32),
            "key": key,
            "emitted": key.new_zeros((), dtype=torch.bool),
            "fill_at": key.new_ones((), dtype=torch.float32),
            "second": key.new_zeros((), dtype=torch.bool),
        }

    def apply(self, params, carry, obs):
        """Steer by phase: gather bricks, place one by the wall, climb and eat."""
        params = _params_or_default(params, self, obs.spatial.device)
        near_cells, far_cells = _patches(obs)
        key = carry["key"]
        phase = carry["phase"]
        timer = carry["timer"]
        fill = obs.scalar[8]
        zero = 0.0
        brick_n = _brick_scores(near_cells)
        brick_f = _brick_scores(far_cells, far=True)
        collect, k1, _i, _a = _steer(brick_n, brick_f, near_cells, key, _PICK_UP, 0.15, 0.15)
        wall_n = _wall_scores(near_cells)
        nav, k2, _i2, _a2 = _steer(wall_n, _wall_scores(far_cells, far=True), near_cells, key, _NONE, 0.5, 0.5)
        air = _airlike(near_cells)
        ahead_wall = wall_n[22] > 0.5
        side_wall = (wall_n[14] > 0.5) | (wall_n[17] > 0.5) | (wall_n[12] > 0.5) | (wall_n[15] > 0.5)
        has_brick = fill > 0.05
        fresh = ~carry["emitted"]
        trig_right = fresh & has_brick & ahead_wall & air[14]
        trig_left = fresh & has_brick & ahead_wall & ~air[14] & air[12]
        trig_ahead = fresh & has_brick & air[22] & side_wall & ~ahead_wall
        trig = trig_right | trig_left | trig_ahead
        place_yaw = torch.where(trig_right, 0.9, torch.where(trig_left, -0.9, zero))
        place_logits = _make_logits(near_cells, _PLACE, yaw=place_yaw)
        place_phase = torch.where(trig, place_logits, nav)
        climb_phase, second_trig, k3 = _phase_action(
            near_cells, far_cells, params, key, brick_n, air, ahead_wall, has_brick, carry["second"]
        )
        logits = torch.where(phase == _COLLECT, collect, torch.where(phase == _STEP_PLACE, place_phase, climb_phase))
        next_key = torch.where(phase == _COLLECT, k1, torch.where(phase == _STEP_PLACE, k2, k3))
        emitted = carry["emitted"] | (trig & (phase == _STEP_PLACE))
        fill_at = torch.where(trig & (phase == _STEP_PLACE) & ~carry["emitted"], fill, carry["fill_at"])
        placed = carry["emitted"] & (fill < carry["fill_at"] - 0.01)
        to_place = (phase == _COLLECT) & ((fill >= 0.45) | (timer > 120))
        to_climb = (phase == _STEP_PLACE) & (placed | (timer > 90))
        new_phase = torch.where(to_climb, _CLIMB_AND_EAT, torch.where(to_place, _STEP_PLACE, phase))
        new_timer = torch.where(new_phase != phase, 0, timer + 1)
        new_carry = {
            "phase": new_phase,
            "timer": new_timer,
            "key": next_key,
            "emitted": emitted,
            "fill_at": fill_at,
            "second": carry["second"] | (second_trig & (phase == _CLIMB_AND_EAT)),
        }
        return _base_action(logits, obs), new_carry

    def default_params(self) -> dict:
        """Return the red fruit prototype."""
        return {"target_rgb": _default_rgb()[:1]}
