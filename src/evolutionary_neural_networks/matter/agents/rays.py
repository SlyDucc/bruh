"""Foveated forward raycaster for long-range agent vision (ADR 0012, layer 5).

Casts 27 forward rays (9 foveated yaw angles by 3 terrain-hugging pitch angles) up to `vision_range` voxels using a
precomputed table of voxel face crossings per cardinal facing. Each ray stops at the first non-empty material or living
body and returns 10 un-blurred channels aligned with the near-patch layout: RGB, state, log density, temperature,
light, proximity (slot 7), zero (slot 8, no constant hit-flag DC bias), and other-agent presence. Never names a
material.
"""

from __future__ import annotations

import math
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from sim.cells import Cells
from sim.chemistry import Chemistry

from .bodies import Bodies, occupancy_mask

YAW_ANGLES_DEG: tuple[float, ...] = (-50.0, -32.0, -18.0, -8.0, 0.0, 8.0, 18.0, 32.0, 50.0)
PITCH_ANGLES_DEG: tuple[float, ...] = (-6.0, 0.0, 6.0)
N_RAYS = len(YAW_ANGLES_DEG) * len(PITCH_ANGLES_DEG)

# Cardinal basis matching `actions._basis_jax`: facing 0=+x, 1=+z, 2=-x, 3=-z.
_FWD_BASIS = ((1, 0), (0, 1), (-1, 0), (0, -1))
_RIGHT_BASIS = ((0, 1), (-1, 0), (0, -1), (1, 0))


def _ray_proximity(entry: np.ndarray, vision_range: int) -> np.ndarray:
    # Test the original face distance. Native cast_ray rounds the bucket to float32 before adding one.
    step = np.ceil(entry).astype(np.float32)
    return np.where(entry <= vision_range, np.float32(1) / (np.float32(1) + step), np.float32(0))


@cache
def _ray_offsets_np(vision_range: int) -> tuple[np.ndarray, np.ndarray]:
    """Return offsets and proximity per crossing, padded to the longest ray with zero proximity."""
    dirs_local = []
    for pitch_deg in PITCH_ANGLES_DEG:
        p = math.radians(pitch_deg)
        cp, sp = math.cos(p), math.sin(p)
        for yaw_deg in YAW_ANGLES_DEG:
            y = math.radians(yaw_deg)
            dirs_local.append((cp * math.cos(y), sp, cp * math.sin(y)))
    dirs_arr = np.asarray(dirs_local, dtype=np.float32)  # (27, 3) in (fwd, up, right)

    # An oblique ray can cross several faces between two integer distances (test_rays.py).
    # From the center of the eye voxel the faces along each axis are half a cell away, then one cell apart.
    with np.errstate(divide="ignore"):  # A ray parallel to a face never crosses it.
        distances = (np.arange(vision_range) + 0.5) / np.abs(dirs_arr[:, :, None])
    distances = distances.reshape(N_RAYS, -1)
    width = int((distances <= vision_range).sum(axis=1).max())
    order = np.argsort(distances, kind="stable")[:, :width]
    entry = np.take_along_axis(distances, order, axis=1)
    proximity = _ray_proximity(entry, vision_range)
    moves = np.eye(3, dtype=np.int32)[order // vision_range]
    counts = np.cumsum(moves, axis=1, dtype=np.int32)
    forward, up, right = np.moveaxis(counts * np.sign(dirs_arr).astype(np.int32)[:, None, :], -1, 0)
    offsets = np.empty((4, N_RAYS, width, 3), dtype=np.int32)
    for facing in range(4):
        fx, fz = _FWD_BASIS[facing]
        rx, rz = _RIGHT_BASIS[facing]
        offsets[facing, :, :, 0] = forward * fx + right * rx
        offsets[facing, :, :, 1] = up
        offsets[facing, :, :, 2] = forward * fz + right * rz
    return offsets, proximity


def _cast_one(
    mat: jax.Array,
    temp: jax.Array,
    light: jax.Array,
    moist: jax.Array | None,
    present: jax.Array,
    table: jax.Array,
    empty: jax.Array,
    pos: jax.Array,
    facing: jax.Array,
    offsets_table: jax.Array,
    proximity_table: jax.Array,
) -> jax.Array:
    """Cast 27 foveated rays for one body and return `(27, 10)` un-blurred hit features."""
    sx, sy, sz = mat.shape
    offs = offsets_table[facing]  # (27, R, 3)
    rx = pos[0] + offs[..., 0]
    ry = pos[1] + offs[..., 1]
    rz = pos[2] + offs[..., 2]
    inside = (rx >= 0) & (rx < sx) & (ry >= 0) & (ry < sy) & (rz >= 0) & (rz < sz)
    cx = jnp.clip(rx, 0, sx - 1)
    cy = jnp.clip(ry, 0, sy - 1)
    cz = jnp.clip(rz, 0, sz - 1)
    rmat = mat[cx, cy, cz]
    rpres = present[cx, cy, cz] & ~((rx == pos[0]) & (ry == pos[1]) & (rz == pos[2]))
    hit_step = inside & (proximity_table > 0) & (~empty[rmat] | rpres)
    has_hit = jnp.any(hit_step, axis=-1)  # (27,)
    first_idx = jnp.argmax(hit_step, axis=-1)  # (27,)
    ray_ids = jnp.arange(N_RAYS)
    hx = cx[ray_ids, first_idx]
    hy = cy[ray_ids, first_idx]
    hz = cz[ray_ids, first_idx]
    hmat = mat[hx, hy, hz]
    hfeat = table[hmat]  # (27, 5): RGB, state/3, log density
    if moist is not None:
        hmoist = moist[hx, hy, hz].astype(jnp.float32) * jnp.float32(1.0 / 255.0)
        hfeat = hfeat.at[:, :3].set(hfeat[:, :3] * (1.0 - jnp.float32(0.35) * hmoist[:, None]))
    htemp = jnp.tanh((temp[hx, hy, hz].astype(jnp.float32) - 20.0) * jnp.float32(0.01))[:, None]
    hlight = light[hx, hy, hz].astype(jnp.float32)[:, None]
    hprox = proximity_table[ray_ids, first_idx][:, None]
    # Keep slot 8 at zero (sound in near/aim) so rays do not inject a constant DC offset into the shared retina.
    hzero = jnp.zeros((N_RAYS, 1), dtype=jnp.float32)
    hpres = rpres[ray_ids, first_idx].astype(jnp.float32)[:, None]
    raw = jnp.concatenate([hfeat, htemp, hlight, hprox, hzero, hpres], axis=-1)
    return jnp.where(has_hit[:, None], raw, jnp.zeros_like(raw))


def cast_rays_all(
    cells: Cells,
    bodies: Bodies,
    chem: Chemistry,
    table: jax.Array,
    vision_range: int = 24,
) -> jax.Array:
    """Return `(A, 27, 10)` foveated ray hits for every body (zeros for dead bodies)."""
    offsets_np, proximity_np = _ray_offsets_np(int(vision_range))
    offsets_table = jnp.asarray(offsets_np)
    proximity_table = jnp.asarray(proximity_np)
    present = occupancy_mask(bodies, cells.material.shape)
    cast = lambda pos, facing: _cast_one(  # noqa: E731
        cells.material,
        cells.temp,
        cells.light,
        cells.moisture,
        present,
        table,
        chem.empty,
        pos,
        facing,
        offsets_table,
        proximity_table,
    )
    rays = jax.vmap(cast)(bodies.pos, bodies.facing)
    return jnp.where(bodies.alive[:, None, None], rays, jnp.zeros_like(rays))
