"""Scripted dam-building agent for the Slice 9b building gate (ADR 0012).

Layer 7, beside `scripted.py`: imports that module and `brains.io`
only, names no material, and obeys the `GrowingBrain` duck interface
`initialize_carry(key, obs)` / `apply(params, carry, obs)`. The agent
works purely from `BrainObs`: collect terracotta bricks, seal the
breach in the garden wall, then harvest the irrigated garden. It
expects a multi-slot inventory (`BodyConfig(inventory_size=4)` for
the gate); with one slot it carries a single brick per trip.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..brains.io import BrainAction
from .scripted import (
    _DEFAULT_RGB,
    _EAT,
    _PICK_UP,
    _PLACE,
    _dilate26,
    _edible_scores,
    _params_or_default,
    _patches,
    _steer,
)

__all__ = ["DamBuilder"]

_COLLECT, _SEAL, _HARVEST = 0, 1, 2


def _brick_scores(cells: jax.Array, far: bool = False) -> jax.Array:
    """Score terracotta solids: warm, red-dominant, not too bright."""
    red, green, blue = cells[:, 0], cells[:, 1], cells[:, 2]
    warm = (red > green + 0.15) & (red > blue + 0.25) & (red < 0.78)
    if far:
        ok = warm & (cells[:, 3] < 0.98) & (cells[:, 5] <= 0.4)
    else:
        ok = warm & (cells[:, 3] < 0.1) & (cells[:, 5] <= 0.4)
    return jnp.where(ok, red - blue, jnp.float32(-1.0))


def _breach_scores(cells: jax.Array) -> jax.Array:
    """Score body-level air cells with a solid sill below and solid beside."""
    body_level = ((jnp.arange(27) % 9) // 3) == 1
    solid = cells[:, 3] < 0.1
    below_solid = jnp.zeros((3, 3, 3), dtype=jnp.bool_).at[:, 1:, :].set(solid.reshape(3, 3, 3)[:, :-1, :])
    airlike = (cells[:, 3] > 0.9) & (cells[:, 5] <= 0.4)
    cand = body_level & airlike & below_solid.reshape(27) & _dilate26(solid)
    return jnp.where(cand, jnp.float32(1.0), jnp.float32(-1.0))


def _far_breach_scores(cells: jax.Array) -> jax.Array:
    """Score mixed wall and pit-edge far blocks by low pooled density."""
    body_level = ((jnp.arange(27) % 9) // 3) == 1
    ok = body_level & (cells[:, 3] < 0.98) & (cells[:, 5] <= 0.4)
    return jnp.where(ok, jnp.float32(1.0) - cells[:, 4], jnp.float32(-1.0))


class DamBuilder:
    """Three-phase builder: collect bricks, seal the breach, harvest."""

    def initialize_carry(self, key, obs=None):
        return {
            "phase": jnp.zeros((), jnp.int32),
            "timer": jnp.zeros((), jnp.int32),
            "key": key,
        }

    def apply(self, params, carry, obs):
        """Steer by phase: gather bricks, place them in the breach, eat."""
        params = _params_or_default(params, self)
        near_cells, far_cells = _patches(obs)
        key = carry["key"]
        phase = carry["phase"]
        timer = carry["timer"]
        fill = obs.scalar[8]
        collect, k1, _i, _a = _steer(
            _brick_scores(near_cells), _brick_scores(far_cells, far=True), near_cells, key, _PICK_UP, 0.15, 0.15
        )
        seal, k2, _i2, _a2 = _steer(
            _breach_scores(near_cells), _far_breach_scores(far_cells), near_cells, key, _PLACE, 0.5, 0.5
        )
        seed_proto = params.get("seed_rgb", _DEFAULT_RGB[2])
        early = jnp.concatenate([params["target_rgb"][:1], seed_proto[None, :]], axis=0)
        late = jnp.concatenate([params["target_rgb"], seed_proto[None, :]], axis=0)
        edible_n = jnp.where(timer > 220, _edible_scores(near_cells, late), _edible_scores(near_cells, early))
        edible_f = jnp.where(
            timer > 220, _edible_scores(far_cells, late, far=True), _edible_scores(far_cells, early, far=True)
        )
        harvest, k3, _i3, _a3 = _steer(edible_n, edible_f, near_cells, key, _EAT, 0.65, 0.65)
        next_key = jnp.where(phase == _COLLECT, k1, jnp.where(phase == _SEAL, k2, k3))
        logits = jnp.where(phase == _COLLECT, collect, jnp.where(phase == _SEAL, seal, harvest))
        to_seal = (phase == _COLLECT) & ((fill >= 0.45) | (timer > 300))
        to_harvest = (phase == _SEAL) & (((fill < 0.05) & (timer > 0)) | (timer > 120))
        new_phase = jnp.where(to_harvest, jnp.int32(_HARVEST), jnp.where(to_seal, jnp.int32(_SEAL), phase))
        new_timer = jnp.where(new_phase != phase, jnp.zeros((), jnp.int32), timer + 1)
        new_carry = {"phase": new_phase, "timer": new_timer, "key": next_key}
        return BrainAction(logits=logits), new_carry

    def default_params(self) -> dict:
        """Return red and green food prototypes, plus the seed prototype."""
        return {"target_rgb": _DEFAULT_RGB[:2], "seed_rgb": _DEFAULT_RGB[2]}
