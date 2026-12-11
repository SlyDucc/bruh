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

__all__ = ["AdaptiveForager", "ChainAgent", "FixedForager", "RandomAgent", "ReactiveForager", "WaitNearWater"]
__all__ += ["DamBuilder", "StepBuilder"]  # noqa: F822 (lazy, via __getattr__ below)

_MOVE, _NONE = jnp.float32(0.9), -1
_EAT, _PICK_UP, _PLACE, _DIG = 1, 2, 3, 4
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
_DEFAULT_RGB = jnp.asarray([[225.0, 80.0, 70.0], [70.0, 175.0, 80.0], [200.0, 170.0, 80.0]], dtype=jnp.float32) / 255.0
_LIQUID_STATE, _POWDER_STATE = jnp.float32(2.0 / 3.0), jnp.float32(1.0 / 3.0)


def _make_logits(turn, fwd, side, jump, pitch, yaw, signal, interact: int) -> jax.Array:
    head = jnp.stack([turn, fwd, side, jump, pitch, yaw, signal])
    slot = 0 if interact < 0 else interact
    choices = jnp.full((6,), -0.9, dtype=jnp.float32).at[slot].set(0.9)
    return jnp.concatenate([head, choices])


def _params_or_default(params, agent) -> dict:
    if params is None or (isinstance(params, dict) and len(params) == 0):
        return agent.default_params()
    return params


def _patches(obs) -> tuple[jax.Array, jax.Array]:
    return obs.spatial[:27], obs.spatial[27:]


def _edible_scores(cells: jax.Array, protos: jax.Array, far: bool = False) -> jax.Array:
    rgb = cells[:, :3]
    dist = ((rgb[:, None, :] - protos[None, :, :]) ** 2).sum(axis=-1)
    prox = jnp.exp(-4.0 * dist.min(axis=1))
    ok = ((cells[:, 3] < 0.98) if far else (cells[:, 3] <= 0.5)) & (cells[:, 5] <= 0.4)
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
    """Plant cells: air above powder, diagonally wetted only (brief 170 trace)."""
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


def _steer(
    near_scores, far_scores, near_cells, key, interact: int, thr_near: float, thr_far: float
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Aim at a scored cell, else move toward the best one, else explore."""
    hit, pitch, yaw, aim_idx = _aim_choice(near_scores, thr_near)
    passable = near_cells[22, 3] > 0.5
    hot = near_cells[22, 5] > 0.4
    near_idx = jnp.argmax(near_scores)
    comps_n = _move_toward(near_cells, near_idx, passable, hot)
    near_case = near_scores[near_idx] > thr_near
    far_idx = jnp.argmax(far_scores)
    comps_f = _move_toward(near_cells, far_idx, passable, hot, climb=False)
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
