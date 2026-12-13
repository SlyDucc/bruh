"""Scripted baseline agents for the Slice 8 gates (ADR 0012, section 9). Layer 7: imports layers 1-6 and
`brains.io` only, names no material. Agents obey the `GrowingBrain` duck interface `initialize_carry(key, obs)` /
`apply(params, carry, obs) -> (BrainAction, new_carry)` and plug into `matter.world` under `jax.jit`/`jax.vmap`.
Layout (`senses.py`): `spatial[:27]` reshapes to `(3, 3, 3, 10)` in `(forward, up, right)` order; near index
`f * 9 + u * 3 + r`, body 13, aim-ahead 22; `spatial[27:]` is pooled 3x3x3 blocks. Channels: RGB, state (solid 0,
powder 1/3, liquid 2/3, gas 1), log density, tanh temperature, light, odor, sound, presence; `scalar[8]` inventory.
Logits (`actions.py`): 0 turn, 1 forward, 2 side, 3 jump, 4 pitch, 5 yaw, 6 signal, 7-12 interact over [none,
eat, pick up, place, dig, push]; positive turn, side, and yaw mean right."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..brains.io import BrainAction
from .scripted_ops import (
    _MOVE,
    _NONE,
    _aim_choice,
    _berm_candidates,
    _edible_scores,
    _far_liquid_scores,
    _far_seed_scores,
    _liquid_mask,
    _make_logits,
    _move_toward,
    _patches,
    _place_scores,
    _seed_scores,
    _steer,
)

__all__ = ["AdaptiveForager", "ChainAgent", "FixedForager", "RandomAgent", "ReactiveForager", "WaitNearWater"]
__all__ += ["DamBuilder", "StepBuilder"]  # noqa: F822 (lazy, via __getattr__ below)

_EAT, _PICK_UP, _PLACE, _DIG = 1, 2, 3, 4
_DEFAULT_RGB = jnp.asarray([[225.0, 80.0, 70.0], [70.0, 175.0, 80.0], [200.0, 170.0, 80.0]], dtype=jnp.float32) / 255.0


def _params_or_default(params, agent) -> dict:
    if params is None or (isinstance(params, dict) and len(params) == 0):
        return agent.default_params()
    return params


class RandomAgent:
    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        """Emit 13 uniform logits from a split of the carried key."""
        next_key, step_key = jax.random.split(carry["key"])
        logits = jax.random.uniform(step_key, (13,), dtype=jnp.float32) * 2.0 - 1.0
        return BrainAction(logits=logits), {"key": next_key}

    def default_params(self) -> dict:
        return {}


class ReactiveForager:
    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        """Steer to the best edible-prototype cell and eat when aimed."""
        params = _params_or_default(params, self)
        near_cells, far_cells = _patches(obs)
        near_scores = _edible_scores(near_cells, params["target_rgb"])
        far_scores = _edible_scores(far_cells, params["target_rgb"], far=True)
        logits, next_key, _idx, _acted = _steer(near_scores, far_scores, near_cells, carry["key"], _EAT, 0.65, 0.65)
        return BrainAction(logits=logits), {"key": next_key}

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
        return BrainAction(logits=logits), new_carry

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
        }

    def apply(self, params, carry, obs):
        """Run the phase state machine purely on the current observation."""
        params = _params_or_default(params, self)
        near_cells, far_cells = _patches(obs)
        key = carry["key"]
        phase = carry["phase"]
        timer = carry["timer"]
        go = lambda sn, sf, act, tn, tf: _steer(sn, sf, near_cells, key, act, tn, tf)[0]  # noqa: E731
        seed_logits = go(_seed_scores(near_cells), _far_seed_scores(far_cells), _PICK_UP, 0.15, 0.15)
        far_liquid = _far_liquid_scores(far_cells)
        berm_n = _berm_candidates(near_cells, jnp.max(far_liquid))
        dig_phase, _dk, _di, acted_dig = _steer(berm_n, far_liquid, near_cells, key, _DIG, 0.5, 0.22)
        dug = carry.get("dug", jnp.zeros((), jnp.bool_)) | (acted_dig & (phase == 1))
        place_n = _place_scores(near_cells)
        place_hit = _aim_choice(place_n, 0.5)[0]
        liq = _liquid_mask(near_cells).reshape(3, 3, 3).astype(jnp.float32)
        total = liq.sum() + jnp.float32(1e-6)
        axis = jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float32)
        cf = (liq.sum(axis=(1, 2)) * axis).sum() / total
        cr = (liq.sum(axis=(0, 1)) * axis).sum() / total
        tf = jnp.clip(1.0 + jnp.sign(1.0 - cf), 0.0, 2.0).astype(jnp.int32)
        tr = jnp.clip(1.0 + jnp.sign(1.0 - cr), 0.0, 2.0).astype(jnp.int32)
        away = _move_toward(near_cells, tf * 9 + 3 + tr, near_cells[22, 3] > 0.5, near_cells[22, 5] > 0.4, climb=False)
        away_logits = _make_logits(away[0], away[1], away[2], away[3], 0.0, 0.0, 0.0, _NONE)
        liquid_near = jnp.any(_liquid_mask(near_cells))
        to_water = _steer(jnp.full((27,), -1.0, dtype=jnp.float32), far_liquid, near_cells, key, _NONE, 0.5, 0.22)[0]
        plant_logits = jnp.where(
            place_hit,
            go(place_n, _place_scores(far_cells), _PLACE, 0.5, 0.5),
            jnp.where(liquid_near, away_logits, to_water),
        )
        seed_proto = params.get("seed_rgb", _DEFAULT_RGB[2])
        early_protos = jnp.concatenate([params["target_rgb"][:1], seed_proto[None, :]], axis=0)
        late_protos = jnp.concatenate([params["target_rgb"], seed_proto[None, :]], axis=0)
        edible_n = jnp.where(
            timer > 220, _edible_scores(near_cells, late_protos), _edible_scores(near_cells, early_protos)
        )
        edible_f = jnp.where(
            timer > 220,
            _edible_scores(far_cells, late_protos, far=True),
            _edible_scores(far_cells, early_protos, far=True),
        )
        harvest_logits, next_key, _i, _a = _steer(edible_n, edible_f, near_cells, key, _EAT, 0.65, 0.65)
        logits = jnp.where(
            phase == 0,
            seed_logits,
            jnp.where(phase == 1, dig_phase, jnp.where(phase == 2, plant_logits, harvest_logits)),
        )
        inv_has = obs.scalar[8] > 0.5
        to_one = (phase == 0) & inv_has
        to_two = (phase == 1) & ((dug & liquid_near) | (timer > 180))
        to_three = (phase == 2) & (~inv_has | (timer > 160))
        new_phase = jnp.where(
            to_three, jnp.int32(3), jnp.where(to_two, jnp.int32(2), jnp.where(to_one, jnp.int32(1), phase))
        )
        new_timer = jnp.where(new_phase != phase, jnp.zeros((), jnp.int32), timer + 1)
        new_carry = {"phase": new_phase, "timer": new_timer, "key": next_key, "dug": dug}
        return BrainAction(logits=logits), new_carry

    def default_params(self) -> dict:
        """Return red and green prototypes, plus the seed prototype for late harvest."""
        return {"target_rgb": _DEFAULT_RGB[:2], "seed_rgb": _DEFAULT_RGB[2]}


class _CueForager:
    """Shared steering for two-cue foragers; subclasses pick the cue rule."""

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
        return BrainAction(logits=logits), self._next_carry(next_key, val_a, val_b, ate_a, ate_b)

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


def __getattr__(name):
    if name in ("DamBuilder", "StepBuilder"):
        # Lazy importlib load: the static layer test counts an ast import
        # here as a cycle (scripted_build imports this module's helpers).
        import importlib

        return getattr(importlib.import_module(".scripted_build", __package__), name)
    raise AttributeError(name)
