"""Cell scores for scripted agents: which seen cells look like food, water, seeds or planting spots.

Layer 7, inside the `scripted` package. Works on the sense patch layout in the `agents.py` docstring. Names no
material and imports no project module.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

_LIQUID_STATE, _POWDER_STATE = jnp.float32(2.0 / 3.0), jnp.float32(1.0 / 3.0)

# Channels 0 to 4 (RGB, state, log density) of what the room holds: sky, soil, stone, the outer shell and water.
_ROOM = ((0.667, 0.784, 0.922, 1.0, 0.079), (0.431, 0.314, 0.196, 0.333, 0.709))
_ROOM += ((0.510, 0.510, 0.529, 0.0, 0.790), (0.235, 0.235, 0.255, 0.0, 0.852))
_WATER = (0.157, 0.392, 0.863, 0.667, 0.691)
_BERM, _SEED = (0.706, 0.471, 0.353, 0.333, 0.724), (0.784, 0.667, 0.314, 0.333, 0.680)
_PLANT, _FRUIT = (0.275, 0.686, 0.314, 0.0, 0.669), (0.882, 0.314, 0.275, 0.0, 0.680)


def _share_weights(target: tuple[float, ...], room: tuple[tuple[float, ...], ...]) -> np.ndarray:
    """Return the least-norm affine weights that read 1 on the target and 0 on each prototype of the room."""
    rows = np.asarray([(*row, 1.0) for row in (target, *room)])
    return np.linalg.pinv(rows)[:, 0].astype(np.float32)


# The berm stays shut until the first dig, so no water is in view while the agent looks for it.
_BERM_WEIGHTS, _SEED_WEIGHTS = _share_weights(_BERM, _ROOM), _share_weights(_SEED, (*_ROOM, _WATER))
_PLANT_WEIGHTS, _FRUIT_WEIGHTS = (_share_weights(food, (*_ROOM, _WATER)) for food in (_PLANT, _FRUIT))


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


def _brick_scores(cells: jax.Array, far: bool = False) -> jax.Array:
    """Score terracotta solids: warm, red-dominant, not too bright."""
    red, green, blue = cells[:, 0], cells[:, 1], cells[:, 2]
    warm = (red > green + 0.15) & (red > blue + 0.25) & (red < 0.78)
    if far:
        ok = warm & (cells[:, 3] < 0.98) & (cells[:, 5] <= 0.4)
    else:
        ok = warm & (cells[:, 3] < 0.1) & (cells[:, 5] <= 0.4)
    return jnp.where(ok, red - blue, jnp.float32(-1.0))


def _food_scores(cells: jax.Array, protos: jax.Array, far: bool = False) -> jax.Array:
    """Score food, but never a brick: terracotta is close to the red fruit prototype."""
    return jnp.where(_brick_scores(cells, far) > 0.15, jnp.float32(-1.0), _edible_scores(cells, protos, far))


def _liquid_mask(cells: jax.Array) -> jax.Array:
    return (jnp.abs(cells[:, 3] - _LIQUID_STATE) < 0.1) & (cells[:, 2] > cells[:, 0] + 0.15)


def _powder_mask(cells: jax.Array) -> jax.Array:
    return jnp.abs(cells[:, 3] - _POWDER_STATE) < 0.09


def _berm_candidates(cells: jax.Array) -> jax.Array:
    """Score aimable body-level cells (22, 14, 12) that are cool powder and not a loose golden seed.

    The berm hides the water behind it, so a berm must not need visible water.
    """
    side = jnp.any(jnp.asarray([22, 14, 12])[:, None] == jnp.arange(27)[None, :], axis=0)
    cand = _powder_mask(cells) & (cells[:, 5] <= 0.4) & (_seed_scores(cells) <= 0.15)
    return jnp.where(side & cand, jnp.float32(1.0), jnp.float32(-1.0))


def _far_share(cells: jax.Array, weights: np.ndarray) -> jax.Array:
    """Return the share of one material in each body-level far block; other blocks get -1.

    A far block is the mean of the cells in view, so one target cell among sky and soil barely moves its color.
    The weights cancel the rest of the room and leave the target share.
    """
    body_level = ((jnp.arange(27) % 9) // 3) == 1
    ok = body_level & (cells[:, 4] > 0.0) & (cells[:, 5] <= 0.4)
    return jnp.where(ok, cells[:, :5] @ weights[:5] + weights[5], jnp.float32(-1.0))


def _far_berm_scores(cells: jax.Array) -> jax.Array:
    return _far_share(cells, _BERM_WEIGHTS)


def _far_seed_scores(cells: jax.Array) -> jax.Array:
    return _far_share(cells, _SEED_WEIGHTS)


def _far_plant_scores(cells: jax.Array) -> jax.Array:
    return _far_share(cells, _PLANT_WEIGHTS)


def _far_food_scores(cells: jax.Array) -> jax.Array:
    """Return the share of the most common food in each body-level far block; other blocks get -1."""
    shares = [_far_share(cells, weights) for weights in (_FRUIT_WEIGHTS, _PLANT_WEIGHTS, _SEED_WEIGHTS)]
    return jnp.max(jnp.stack(shares), axis=0)


def _seed_scores(cells: jax.Array) -> jax.Array:
    ok = _powder_mask(cells) & (cells[:, 5] <= 0.4)
    golden = (cells[:, 0] - cells[:, 2]) + (cells[:, 1] - cells[:, 2]) - 1.5 * cells[:, 2]
    return jnp.where(ok, golden, jnp.float32(-1.0))


def _place_scores(cells: jax.Array) -> jax.Array:
    """Plant cells: air above damp powder. Moisture darkens a cell, and a seed on dry soil does not sprout."""
    damp = _powder_mask(cells) & (cells[:, 0] < 0.40)
    below_damp = jnp.zeros((3, 3, 3), dtype=jnp.bool_).at[:, 1:, :].set(damp.reshape(3, 3, 3)[:, :-1, :])
    airlike = (cells[:, 3] > 0.9) & (cells[:, 5] < 0.2)
    return jnp.where(airlike & below_damp.reshape(27), jnp.float32(1.0), jnp.float32(-1.0))


def _far_liquid_scores(cells: jax.Array) -> jax.Array:
    blue = cells[:, 2] - cells[:, 0]
    return jnp.where((cells[:, 3] < 0.92) & (blue > 0.22), blue, jnp.float32(-1.0))
