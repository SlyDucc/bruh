"""Scripted building agents: the dam builder and the step builder.

Layer 7, inside the `scripted` package: names no material and obeys the `GrowingBrain` duck interface
`initialize_carry(key, obs)` / `apply(params, carry, obs)`. Both agents expect a multi-slot inventory
(`BodyConfig(inventory_size=4)` for the gates); with one slot they carry a single brick per trip.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ...brains.io import BrainAction
from .agents import _DEFAULT_RGB, _EAT, _PICK_UP, _PLACE, _params_or_default
from .scoring import _edible_scores, _patches
from .steering import _NONE, _make_logits, _seek, _steer

__all__ = ["DamBuilder", "StepBuilder"]

_COLLECT, _SEAL, _HARVEST = 0, 1, 2
_STEP_PLACE, _CLIMB_AND_EAT = 1, 2


def _brick_scores(cells: jax.Array, far: bool = False) -> jax.Array:
    """Score terracotta solids: warm, red-dominant, not too bright."""
    red, green, blue = cells[:, 0], cells[:, 1], cells[:, 2]
    warm = (red > green + 0.15) & (red > blue + 0.25) & (red < 0.78)
    if far:
        ok = warm & (cells[:, 3] < 0.98) & (cells[:, 5] <= 0.4)
    else:
        ok = warm & (cells[:, 3] < 0.1) & (cells[:, 5] <= 0.4)
    return jnp.where(ok, red - blue, jnp.float32(-1.0))


def _solid_grid(cells: jax.Array) -> jax.Array:
    """Flag solids as a `(3, 3, 3)` grid. A hidden cell reads zero in every channel, so a solid also needs density."""
    return ((cells[:, 3] < 0.1) & (cells[:, 4] > 0.0)).reshape(3, 3, 3)


def _breach_scores(cells: jax.Array) -> jax.Array:
    """Score body-level open cells with solid above and below: a gap in a wall, not open floor.

    Water in the gap counts, because it moves on and leaves room for a brick. The body's own cell does not count.
    """
    solid = _solid_grid(cells)
    is_open = ((cells[:, 3] >= 0.1) & (cells[:, 5] <= 0.4)).reshape(3, 3, 3)[:, 1]
    gap = (is_open & solid[:, 0] & solid[:, 2]).at[1, 1].set(False)
    return jnp.full((3, 3, 3), -1.0, jnp.float32).at[:, 1].set(jnp.where(gap, 1.0, -1.0)).reshape(27)


def _in_wall(cells: jax.Array) -> jax.Array:
    """Flag body-level cells with solid above. The cell itself hides what is below it."""
    return jnp.zeros((3, 3, 3), jnp.bool_).at[:, 1].set(_solid_grid(cells)[:, 2]).reshape(27)


class DamBuilder:
    """Three-phase builder: collect bricks, seal the breach, harvest."""

    def initialize_carry(self, key, obs=None):
        return {
            "phase": jnp.zeros((), jnp.int32),
            "timer": jnp.zeros((), jnp.int32),
            "key": key,
            "laid": jnp.zeros((), jnp.int32),
            "fill": jnp.zeros((), jnp.float32),
        }

    def apply(self, params, carry, obs):
        """Steer by phase: gather bricks, place them in the breach, eat."""
        params = _params_or_default(params, self)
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
        loose = jnp.where(fixed, -1.0, bricks)
        far_bricks = jnp.where(jnp.any(fixed), -1.0, _brick_scores(far_cells, far=True))
        collect, next_key, _i, _a = _steer(loose, far_bricks, near_cells, key, _PICK_UP, 0.15, 0.15)
        # Pooled far blocks cannot tell the breach from the pit edge, so patrol until the breach is near.
        gaps = _breach_scores(near_cells)
        seal, _hit = _seek(gaps, jnp.full((27,), -1.0), near_cells, key, _PLACE, 0.5, 0.5)
        # Water leaves at every step, so a brick in hand goes into the breach before the next brick is fetched.
        collect = jnp.where((fill > 0.05) & (jnp.max(gaps) > 0.5), seal, collect)
        seed_proto = params.get("seed_rgb", _DEFAULT_RGB[2])
        early = jnp.concatenate([params["target_rgb"][:1], seed_proto[None, :]], axis=0)
        late = jnp.concatenate([params["target_rgb"], seed_proto[None, :]], axis=0)
        edible_n = jnp.where(timer > 220, _edible_scores(near_cells, late), _edible_scores(near_cells, early))
        edible_f = jnp.where(
            timer > 220, _edible_scores(far_cells, late, far=True), _edible_scores(far_cells, early, far=True)
        )
        harvest, _key, _i3, _a3 = _steer(edible_n, edible_f, near_cells, key, _EAT, 0.65, 0.65)
        logits = jnp.where(phase == _COLLECT, collect, jnp.where(phase == _SEAL, seal, harvest))
        to_seal = (phase == _COLLECT) & ((fill >= 0.45) | (timer > 300))
        # Two bricks fill the widest breach.
        sealed = (laid >= 2) | ((phase == _SEAL) & (((fill < 0.05) & (timer > 0)) | (timer > 120)))
        to_harvest = (phase != _HARVEST) & sealed
        new_phase = jnp.where(to_harvest, jnp.int32(_HARVEST), jnp.where(to_seal, jnp.int32(_SEAL), phase))
        new_timer = jnp.where(new_phase != phase, jnp.zeros((), jnp.int32), timer + 1)
        new_carry = {"phase": new_phase, "timer": new_timer, "key": next_key, "laid": laid, "fill": fill}
        return BrainAction(logits=logits), new_carry

    def default_params(self) -> dict:
        """Return red and green food prototypes, plus the seed prototype."""
        return {"target_rgb": _DEFAULT_RGB[:2], "seed_rgb": _DEFAULT_RGB[2]}


def _wall_scores(cells: jax.Array, far: bool = False) -> jax.Array:
    """Score bright neutral-gray solids in the upper rows (a tall wall)."""
    red, green, blue = cells[:, 0], cells[:, 1], cells[:, 2]
    gray = (jnp.abs(red - green) < 0.08) & (jnp.abs(green - blue) < 0.08) & (red > 0.35) & (red < 0.72)
    solid = (cells[:, 3] < 0.5) if far else (cells[:, 3] < 0.1)
    upper = ((jnp.arange(27) % 9) // 3) >= 1
    return jnp.where(gray & solid & upper, jnp.float32(1.0), jnp.float32(-1.0))


def _airlike(cells: jax.Array) -> jax.Array:
    """Flag empty cells: gas state and no heat shimmer."""
    return (cells[:, 3] > 0.9) & (cells[:, 5] <= 0.4)


def _phase_action(near_cells, far_cells, params, key, brick_n, brick_f, air, ahead_wall, has_brick, second_done):
    """Return the climb-phase logits and the second-brick trigger for one step."""
    zero = jnp.float32(0.0)
    # Terracotta is close to the red prototype; never target it as food.
    edible_n = jnp.where(brick_n > 0.15, jnp.float32(-1.0), _edible_scores(near_cells, params["target_rgb"]))
    edible_f = jnp.where(brick_f > 0.15, jnp.float32(-1.0), _edible_scores(far_cells, params["target_rgb"], far=True))
    edible_logits, k3, _i3, hit_e = _steer(edible_n, edible_f, near_cells, key, _EAT, 0.65, 0.65)
    near_edible = edible_n[jnp.argmax(edible_n)] > 0.65
    # Explicit step-up geometry: climb a brick or wall directly ahead when
    # the cell above it is clear, else a brick beside the body likewise.
    step = jnp.float32(0.9)
    fwd_step = _make_logits(zero, step, zero, step, zero, zero, zero, _NONE)
    right_step = _make_logits(zero, zero, step, step, zero, zero, zero, _NONE)
    left_step = _make_logits(zero, zero, -step, step, zero, zero, zero, _NONE)
    climb_fwd = ((brick_n[22] > 0.15) | ahead_wall) & air[25]
    climb_right = (brick_n[14] > 0.15) & air[17]
    climb_left = (brick_n[12] > 0.15) & air[15]
    climb_move = jnp.where(
        climb_fwd, fwd_step, jnp.where(climb_right, right_step, jnp.where(climb_left, left_step, edible_logits))
    )
    climb_phase = jnp.where(hit_e | near_edible, edible_logits, climb_move)
    second_trig = has_brick & (brick_n[10] > 0.15) & ahead_wall & (air[14] | air[12]) & ~second_done
    second_yaw = jnp.where(air[14], jnp.float32(0.9), jnp.float32(-0.9))
    second_logits = _make_logits(zero, zero, zero, zero, zero, second_yaw, zero, _PLACE)
    climb_phase = jnp.where(second_trig, second_logits, climb_phase)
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
            "phase": jnp.zeros((), jnp.int32),
            "timer": jnp.zeros((), jnp.int32),
            "key": key,
            "emitted": jnp.zeros((), jnp.bool_),
            "fill_at": jnp.ones((), jnp.float32),
            "second": jnp.zeros((), jnp.bool_),
        }

    def apply(self, params, carry, obs):
        """Steer by phase: gather bricks, place one by the wall, climb and eat."""
        params = _params_or_default(params, self)
        near_cells, far_cells = _patches(obs)
        key = carry["key"]
        phase = carry["phase"]
        timer = carry["timer"]
        fill = obs.scalar[8]
        zero = jnp.float32(0.0)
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
        place_yaw = jnp.where(trig_right, jnp.float32(0.9), jnp.where(trig_left, jnp.float32(-0.9), zero))
        place_logits = _make_logits(zero, zero, zero, zero, zero, place_yaw, zero, _PLACE)
        place_phase = jnp.where(trig, place_logits, nav)
        climb_phase, second_trig, k3 = _phase_action(
            near_cells, far_cells, params, key, brick_n, brick_f, air, ahead_wall, has_brick, carry["second"]
        )
        logits = jnp.where(phase == _COLLECT, collect, jnp.where(phase == _STEP_PLACE, place_phase, climb_phase))
        next_key = jnp.where(phase == _COLLECT, k1, jnp.where(phase == _STEP_PLACE, k2, k3))
        emitted = carry["emitted"] | (trig & (phase == _STEP_PLACE))
        fill_at = jnp.where(trig & (phase == _STEP_PLACE) & ~carry["emitted"], fill, carry["fill_at"])
        placed = carry["emitted"] & (fill < carry["fill_at"] - 0.01)
        to_place = (phase == _COLLECT) & ((fill >= 0.45) | (timer > 120))
        to_climb = (phase == _STEP_PLACE) & (placed | (timer > 90))
        new_phase = jnp.where(to_climb, jnp.int32(_CLIMB_AND_EAT), jnp.where(to_place, jnp.int32(_STEP_PLACE), phase))
        new_timer = jnp.where(new_phase != phase, jnp.zeros((), jnp.int32), timer + 1)
        new_carry = {
            "phase": new_phase,
            "timer": new_timer,
            "key": next_key,
            "emitted": emitted,
            "fill_at": fill_at,
            "second": carry["second"] | (second_trig & (phase == _CLIMB_AND_EAT)),
        }
        return BrainAction(logits=logits), new_carry

    def default_params(self) -> dict:
        """Return the red fruit prototype."""
        return {"target_rgb": _DEFAULT_RGB[:1]}
