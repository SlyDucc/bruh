"""Scripted baseline agents for the Slice 8 gates (ADR 0012, section 9). Layer 7: imports layers 1-6 and
`brains.io` only, names no material. Agents obey the `GrowingBrain` duck interface `initialize_carry(key, obs)` /
`apply(params, carry, obs) -> (BrainAction, new_carry)` and plug into `matter.world` under `jax.jit`/`jax.vmap`.
Layout (`agents/senses.py`): `spatial[:27]` reshapes to `(3, 3, 3, 10)` in `(forward, up, right)` order; near index
`f * 9 + u * 3 + r`, body 13, aim-ahead 22; `spatial[27:]` is pooled 3x3x3 blocks. Channels: RGB, state (solid 0,
powder 1/3, liquid 2/3, gas 1), log density, tanh temperature, light, odor, sound, presence; `scalar[8]` inventory.
Logits (`agents/actions.py`): 0 turn, 1 forward, 2 side, 3 jump, 4 pitch, 5 yaw, 6 signal, 7-12 interact over [none,
eat, pick up, place, dig, push]; positive turn, side, and yaw mean right."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ...brains.io import BrainAction
from ..agents.senses import signal_channels_for
from .scoring import (
    _berm_candidates,
    _edible_scores,
    _far_berm_scores,
    _far_food_scores,
    _far_liquid_scores,
    _far_plant_scores,
    _far_seed_scores,
    _food_scores,
    _liquid_mask,
    _patches,
    _place_scores,
    _seed_scores,
)
from .steering import _MOVE, _NONE, _aim_choice, _make_logits, _seek, _steer, _stop_at_gap

__all__ = [
    "AdaptiveForager",
    "BlindForager",
    "CarefulForager",
    "ChainAgent",
    "FixedForager",
    "RandomAgent",
    "ReactiveForager",
    "WaitNearWater",
]

_EAT, _PICK_UP, _PLACE, _DIG = 1, 2, 3, 4
_FAR_SHARE = 0.02  # one cell in a full far block of 27 has a share of 0.037
_STARVING = 0.35  # share of full health; a body loses health only after its energy is gone
_WAIT = _make_logits(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, _NONE)
_DEFAULT_RGB = jnp.asarray([[225.0, 80.0, 70.0], [70.0, 175.0, 80.0], [200.0, 170.0, 80.0]], dtype=jnp.float32) / 255.0


def _params_or_default(params, agent) -> dict:
    if params is None or (isinstance(params, dict) and len(params) == 0):
        return agent.default_params()
    return params


def _base_action(logits, obs):
    """These baselines use only the first signal and emit silence on every extra channel."""
    extra = max(0, signal_channels_for(obs.scalar.shape[-1]) - 1)
    return BrainAction(logits=jnp.pad(logits, (0, extra)) if extra else logits)


class RandomAgent:
    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        """Emit 13 uniform logits from a split of the carried key."""
        next_key, step_key = jax.random.split(carry["key"])
        logits = jax.random.uniform(step_key, (13,), dtype=jnp.float32) * 2.0 - 1.0
        return _base_action(logits, obs), {"key": next_key}

    def default_params(self) -> dict:
        return {}


class BlindForager:
    """Walk and bite at every step without any sense, to show how much food needs no skill.

    The default turns at random and jumps, which suits hills. `patrol=True` walks long lines on a timer and also bites
    to the right, which suits level ground.
    """

    def __init__(self, *, patrol: bool = False):
        self._patrol = bool(patrol)

    def initialize_carry(self, key, obs=None):
        return {"key": key, "step": jnp.zeros((), jnp.int32)}

    def apply(self, params, carry, obs):
        """Return the action of this step, which depends only on the key and the step count."""
        next_key, key = jax.random.split(carry["key"])
        logits = self._patrol_logits(carry["step"]) if self._patrol else self._roam_logits(key, carry["step"])
        return _base_action(logits, obs), {"key": next_key, "step": carry["step"] + 1}

    @staticmethod
    def _roam_logits(key, step):
        """Bite ahead, below and from a jump in turn."""
        u, phase = jax.random.uniform(key), step % 3
        turn = jnp.where(u < 0.05, _MOVE, jnp.where(u < 0.1, -_MOVE, 0.0))
        pitch, jump = jnp.where(phase == 1, -_MOVE, 0.0), jnp.where(phase == 2, _MOVE, 0.0)
        return _make_logits(turn, _MOVE, 0.0, jump, pitch, 0.0, 0.0, _EAT)

    @staticmethod
    def _patrol_logits(step):
        """Walk and bite ahead, then stand and bite to the right. Turn right every 90 steps."""
        stands = step % 2 == 1
        turn = jnp.where(step % 90 == 89, _MOVE, 0.0)
        fwd, yaw = jnp.where(stands, 0.0, _MOVE), jnp.where(stands, _MOVE, 0.0)
        return _make_logits(turn, fwd, 0.0, 0.0, 0.0, yaw, 0.0, _EAT)

    def default_params(self) -> dict:
        return {}


class ReactiveForager:
    """Forager without memory. `skip_bricks` keeps it from biting bricks, which look like red fruit."""

    def __init__(self, *, vision_rays: bool = False, skip_bricks: bool = False):
        self._vision_rays = bool(vision_rays)
        self._skip_bricks = bool(skip_bricks)

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        """Steer to the best edible-prototype cell and eat when aimed."""
        params = _params_or_default(params, self)
        near_cells, far_cells = _patches(obs)
        near_scores = _edible_scores(near_cells, params["target_rgb"], sharp=self._vision_rays)
        far_scores = _edible_scores(far_cells, params["target_rgb"], far=True, rays=self._vision_rays)
        if self._skip_bricks:
            near_scores = _food_scores(near_cells, params["target_rgb"])
            far_scores = _food_scores(far_cells, params["target_rgb"], far=True)
        logits, next_key, _idx, _acted = _steer(
            near_scores,
            far_scores,
            near_cells,
            carry["key"],
            _EAT,
            0.65,
            0.65,
            vision_rays=self._vision_rays,
        )
        return _base_action(logits, obs), {"key": next_key}

    def default_params(self) -> dict:
        return {"target_rgb": _DEFAULT_RGB}


class CarefulForager:
    """Use the senses for food and for the floor: walk to food in view, bite only food, and turn away from a gap."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        """Seek the nearest food, or patrol in straight lines while none is in view, and never step off an edge."""
        params = _params_or_default(params, self)
        near, far = _patches(obs)
        next_key, key = jax.random.split(carry["key"])
        near_scores = _edible_scores(near, params["target_rgb"], sharp=True)
        logits, _hit = _seek(near_scores, _far_food_scores(far), near, key, _EAT, 0.65, _FAR_SHARE)
        logits = _stop_at_gap(logits, near, jax.random.fold_in(key, 2))
        return _base_action(logits, obs), {"key": next_key}

    def default_params(self) -> dict:
        return {"target_rgb": _DEFAULT_RGB}


class WaitNearWater:
    def initialize_carry(self, key, obs=None):
        return {"key": key, "timer": jnp.zeros((), jnp.int32)}

    def apply(self, params, carry, obs):
        """Eat an aimed edible, else stay by liquid, else steer to liquid."""
        params = _params_or_default(params, self)
        near_cells, far_cells = _patches(obs)
        hit, pitch, yaw, _idx = _aim_choice(_edible_scores(near_cells, params["target_rgb"]), 0.65)
        eat_logits = _make_logits(0.0, 0.0, 0.0, 0.0, pitch, yaw, jnp.float32(0.0), _EAT)
        liquid_near = jnp.any(_liquid_mask(near_cells))
        scanning = (carry["timer"] % 4) == 0
        turn = jnp.where(scanning, _MOVE, jnp.float32(0.0))
        stay_logits = _make_logits(turn, 0.0, 0.0, 0.0, 0.0, 0.0, jnp.float32(0.0), _NONE)
        liquid_near_scores = jnp.where(_liquid_mask(near_cells), jnp.float32(1.0), jnp.float32(-1.0))
        nav_logits, next_key, _nidx, _acted = _steer(
            liquid_near_scores, _far_liquid_scores(far_cells), near_cells, carry["key"], _NONE, 0.5, 0.2
        )
        logits = jnp.where(hit, eat_logits, jnp.where(liquid_near, stay_logits, nav_logits))
        new_carry = {"key": next_key, "timer": carry["timer"] + 1}
        return _base_action(logits, obs), new_carry

    def default_params(self) -> dict:
        return {"target_rgb": _DEFAULT_RGB}


class ChainAgent:
    """Four-phase chain: fetch a golden seed, dig a berm, plant, then harvest."""

    def initialize_carry(self, key, obs=None):
        return {
            "phase": jnp.zeros((), jnp.int32),
            "timer": jnp.zeros((), jnp.int32),
            "key": key,
            "dug": jnp.zeros((), jnp.bool_),
            "away": jnp.zeros((), jnp.int32),
        }

    def apply(self, params, carry, obs):
        """Run the phase state machine purely on the current observation."""
        params = _params_or_default(params, self)
        near, far = _patches(obs)
        phase, timer = carry["phase"], carry["timer"]
        next_key, key = jax.random.split(carry["key"])
        fetch, _hit = _seek(_seed_scores(near), _far_seed_scores(far), near, key, _PICK_UP, 0.15, _FAR_SHARE)
        dig, digging = _seek(_berm_candidates(near), _far_berm_scores(far), near, key, _DIG, 0.5, _FAR_SHARE)
        # The gap opens a few steps before the water arrives.
        dig = jnp.where(carry["dug"] & ~digging, _WAIT, dig)
        plant, _hit = _seek(_place_scores(near), jnp.full((27,), -1.0), near, key, _PLACE, 0.5, 0.5)
        harvest, away = _harvest(params, near, far, key, carry["away"], timer)
        logits = jnp.stack([fetch, dig, plant, harvest])[phase]
        dug = carry["dug"] | (digging & (phase == 1))
        carries_seed = obs.scalar[8] > 0.5
        logits = jnp.where(obs.scalar[1] < _STARVING, _last_bite(near, key, carries_seed, logits), logits)
        flooded = dug & jnp.any(_liquid_mask(near))
        done = jnp.stack([carries_seed, flooded | (timer > 180), ~carries_seed, jnp.zeros((), jnp.bool_)])[phase]
        new_carry = {
            "phase": phase + done.astype(jnp.int32),
            "timer": jnp.where(done, jnp.zeros((), jnp.int32), timer + 1),
            "key": next_key,
            "dug": dug,
            "away": away,
        }
        return _base_action(logits, obs), new_carry

    def default_params(self) -> dict:
        """Return the prototypes of ripe food and of the plant that bears it."""
        return {"target_rgb": _DEFAULT_RGB[:2]}


def _last_bite(near, key, carries_seed, logits):
    """Return logits that eat the carried seed or the crop in reach, else the given logits.

    A seed or a plant feeds a starving agent for longer than the crop needs to bear its next fruit.
    """
    crop_near = _edible_scores(near, _DEFAULT_RGB, sharp=True)
    bite, hit = _seek(crop_near, jnp.full((27,), -1.0), near, key, _EAT, 0.65, 0.65)
    # An eat aimed at the empty cell above takes the carried item.
    from_hand = _make_logits(0.0, 0.0, 0.0, 0.0, _MOVE, 0.0, 0.0, _EAT)
    return jnp.where(hit, bite, jnp.where(carries_seed, from_hand, logits))


def _harvest(params, near, far, key, away, timer):
    """Return `(logits, away)`: eat ripe food, else stay by the plant, which bears more fruit than it is worth eaten.

    Water can carry the seed off before it sprouts. Rest while it grows, then look for the plant.
    `away` counts the steps without the plant in view. The agent looks around before it leaves.
    """
    ripe_near = _edible_scores(near, params["target_rgb"][:1], sharp=True)
    plant_near = _edible_scores(near, params["target_rgb"][1:], sharp=True)
    plant_far = _far_plant_scores(far)
    eat, hit = _seek(ripe_near, plant_far, near, key, _EAT, 0.65, _FAR_SHARE)
    # Fruit on top of the plant is out of reach from the floor, and a body falls before it aims.
    leap = _make_logits(0.0, 0.0, 0.0, _MOVE, 0.0, 0.0, 0.0, _EAT)
    eat = jnp.where(~hit & (ripe_near[25] > 0.65), leap, eat)
    away = jnp.where(jnp.max(plant_near) > 0.65, 0, away + 1)
    look = _make_logits(_MOVE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, _NONE)
    leaves = (away > 4) & ((timer > 60) | (jnp.max(plant_far) > _FAR_SHARE))
    leaves = leaves | (jnp.max(ripe_near) > 0.65)
    return jnp.where(leaves, eat, jnp.where(away == 0, _WAIT, look)), away


class _CueForager:
    """Shared steering for two-cue foragers; subclasses pick the cue rule."""

    def _cue_scores(
        self, carry, obs, params, near_cells, far_cells
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return `(near_scores, far_scores, val_a, val_b)`."""
        raise NotImplementedError

    def _next_carry(self, next_key, val_a, val_b, ate_a, ate_b) -> dict:
        raise NotImplementedError

    def apply(self, params, carry, obs):
        """Steer to the chosen cue, eat when aimed, and tag which cue was eaten."""
        params = _params_or_default(params, self)
        near_cells, far_cells = _patches(obs)
        near_scores, far_scores, val_a, val_b = self._cue_scores(carry, obs, params, near_cells, far_cells)
        logits, next_key, aim_idx, acted = _steer(near_scores, far_scores, near_cells, carry["key"], _EAT, 0.65, 0.65)
        aim_rgb = near_cells[jnp.clip(aim_idx, 0, 26), :3]
        dist_a = ((aim_rgb - params["cue_a"]) ** 2).sum()
        dist_b = ((aim_rgb - params["cue_b"]) ** 2).sum()
        ate_a = acted & (dist_a < dist_b)
        ate_b = acted & (dist_b <= dist_a)
        return _base_action(logits, obs), self._next_carry(next_key, val_a, val_b, ate_a, ate_b)

    def default_params(self) -> dict:
        return {"cue_a": _DEFAULT_RGB[0], "cue_b": _DEFAULT_RGB[2]}


class FixedForager(_CueForager):
    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def _cue_scores(self, carry, obs, params, near_cells, far_cells):
        protos = params["cue_a"][None, :]
        zero = jnp.zeros((), jnp.float32)
        return _edible_scores(near_cells, protos), _edible_scores(far_cells, protos, far=True), zero, zero

    def _next_carry(self, next_key, val_a, val_b, ate_a, ate_b):
        return {"key": next_key}


class AdaptiveForager(_CueForager):
    """Learns cue values from reward after each bite and chases the better cue."""

    def initialize_carry(self, key, obs=None):
        zero = jnp.zeros((), jnp.float32)
        flag = jnp.zeros((), jnp.bool_)
        return {"key": key, "val_a": zero, "val_b": zero, "pending_a": flag, "pending_b": flag}

    def _cue_scores(self, carry, obs, params, near_cells, far_cells):
        """Move values halfway toward reward for pending bites, then score the better cue."""
        val_a = jnp.where(carry["pending_a"], 0.5 * carry["val_a"] + 0.5 * obs.reward_delta, carry["val_a"])
        val_b = jnp.where(carry["pending_b"], 0.5 * carry["val_b"] + 0.5 * obs.reward_delta, carry["val_b"])
        protos_a = params["cue_a"][None, :]
        protos_b = params["cue_b"][None, :]
        scores_a = (_edible_scores(near_cells, protos_a), _edible_scores(far_cells, protos_a, far=True))
        scores_b = (_edible_scores(near_cells, protos_b), _edible_scores(far_cells, protos_b, far=True))
        prefer_a = val_a > val_b + 0.5
        prefer_b = val_b > val_a + 0.5
        near_scores = jnp.where(
            prefer_a, scores_a[0], jnp.where(prefer_b, scores_b[0], jnp.maximum(scores_a[0], scores_b[0]))
        )
        far_scores = jnp.where(
            prefer_a, scores_a[1], jnp.where(prefer_b, scores_b[1], jnp.maximum(scores_a[1], scores_b[1]))
        )
        return near_scores, far_scores, val_a, val_b

    def _next_carry(self, next_key, val_a, val_b, ate_a, ate_b):
        return {"key": next_key, "val_a": val_a, "val_b": val_b, "pending_a": ate_a, "pending_b": ate_b}
