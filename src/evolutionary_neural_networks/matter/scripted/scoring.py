"""Cell scores for scripted agents: which seen cells look like food, water, seeds or planting spots.

Layer 7, inside the `scripted` package. Works on the sense patch layout in the `agents.py` docstring. Names no
material and imports no project module.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

_LIQUID_STATE, _POWDER_STATE = jnp.float32(2.0 / 3.0), jnp.float32(1.0 / 3.0)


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
