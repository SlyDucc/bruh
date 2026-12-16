"""Line-of-sight tables and the visibility test for the 9 by 9 by 9 facing patch (ADR 0012, slice 7).

For each patch cell, exact rational arithmetic walks the segment from the eye cell and records the interior voxels
and the edge and vertex gates. The tables and the field-of-view and touch masks convert to JAX arrays on first
use, so import does no JAX work.
"""

import math
from fractions import Fraction
from functools import cache
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np

PATCH_SIZE = 9
_EYE = (2, 4, 4)  # body cell in the facing frame; eye for line of sight
_EYE_FLAT = _EYE[0] * 81 + _EYE[1] * 9 + _EYE[2]


def _flat(cell) -> int:
    """Return the flat patch index of one `(f, u, r)` cell."""
    return cell[0] * 81 + cell[1] * 9 + cell[2]


def _trace_ray_voxels(delta):
    """Return `(events, crossings, voxels)` for one eye-to-cell segment.

    Crossing times group by exact Fraction value; each sub-interval
    midpoint maps to the interior voxel the segment passes through.
    """
    center = (Fraction(5, 2), Fraction(9, 2), Fraction(9, 2))
    crossings = {}
    for axis in range(3):
        if delta[axis] == 0:
            continue
        lo = min(center[axis], center[axis] + delta[axis])
        hi = max(center[axis], center[axis] + delta[axis])
        plane = math.floor(lo) + 1
        while plane < hi:
            t = (Fraction(plane) - center[axis]) / delta[axis]
            crossings.setdefault(t, set()).add(axis)
            plane += 1
    events = sorted(crossings)
    bounds = [Fraction(0), *events, Fraction(1)]
    voxels = []
    for i in range(len(bounds) - 1):
        mid = (bounds[i] + bounds[i + 1]) / 2
        voxels.append(tuple(math.floor(center[c] + delta[c] * mid) for c in range(3)))
    return events, crossings, voxels


def _classify_crossings(idx, events, crossings, voxels, edge_gates, vtx_gates):
    """Write the edge and vertex gate rows for one cell from its crossings."""
    edge_idx = 0
    vtx_idx = 0
    for i, t in enumerate(events):
        pre, post = voxels[i], voxels[i + 1]
        axes = sorted(crossings[t])
        if len(axes) == 2:
            flanks = []
            for a_val in (pre[axes[0]], post[axes[0]]):
                for b_val in (pre[axes[1]], post[axes[1]]):
                    cell = list(pre)
                    cell[axes[0]] = a_val
                    cell[axes[1]] = b_val
                    cell = tuple(cell)
                    if cell not in (pre, post):
                        flanks.append(cell)
            assert len(flanks) == 2 and edge_idx < 4
            edge_gates[idx, edge_idx] = [_flat(flanks[0]), _flat(flanks[1])]
            edge_idx += 1
        elif len(axes) == 3:
            assert vtx_idx < 4
            for j, perm in enumerate(permutations(range(3))):
                p1 = list(pre)
                p1[perm[0]] = post[perm[0]]
                p2 = list(p1)
                p2[perm[1]] = post[perm[1]]
                vtx_gates[idx, vtx_idx, j] = [_flat(tuple(p1)), _flat(tuple(p2))]
            vtx_idx += 1
    return edge_idx, vtx_idx


@cache
def _build_los_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact rational segment-plane LOS tables.

    For each patch cell, walk the center-to-center segment from the
    eye cell with Fraction plane-crossing times. Sub-interval
    midpoints give interior voxels; crossings of exactly two planes
    give edge gates; crossings of all three planes give vertex gates
    with six two-step paths. Unused slots pad with the eye flat index,
    which always reads see-through.
    """
    interior = np.full((PATCH_SIZE**3, 12), _EYE_FLAT, dtype=np.int32)
    edge_gates = np.full((PATCH_SIZE**3, 4, 2), _EYE_FLAT, dtype=np.int32)
    vtx_gates = np.full((PATCH_SIZE**3, 4, 6, 2), _EYE_FLAT, dtype=np.int32)
    for f in range(PATCH_SIZE):
        for u in range(PATCH_SIZE):
            for r in range(PATCH_SIZE):
                delta = (f - _EYE[0], u - _EYE[1], r - _EYE[2])
                if delta == (0, 0, 0):
                    continue
                events, crossings, voxels = _trace_ray_voxels(delta)
                idx = _flat((f, u, r))
                mids = []
                for voxel in voxels[1:-1]:
                    if voxel not in mids:
                        mids.append(voxel)
                assert len(mids) <= 12
                for j, voxel in enumerate(mids):
                    interior[idx, j] = _flat(voxel)
                _classify_crossings(idx, events, crossings, voxels, edge_gates, vtx_gates)
    return interior, edge_gates, vtx_gates


_LOS_NAMES = ("_LOS_INTERIOR", "_LOS_EDGE_GATES", "_LOS_VTX_GATES")
_FOV_MASK_NP = np.broadcast_to(np.arange(PATCH_SIZE)[:, None, None] >= 2, (9, 9, 9))
_TOUCH_MASK_NP = np.zeros((9, 9, 9), dtype=bool)
_TOUCH_MASK_NP[(2, 3, 1, 2, 2, 2, 2), (4, 4, 4, 5, 3, 4, 4), (4, 4, 4, 4, 4, 5, 3)] = True


@cache
def _lazy_jax(name: str) -> jax.Array:
    """Return cached JAX LOS table or mask named `name`, converted under compile-time eval (no tracer cached)."""
    source = _FOV_MASK_NP if name == "_FOV_MASK" else _TOUCH_MASK_NP
    if name not in {"_FOV_MASK", "_TOUCH_MASK"}:
        source = _build_los_tables()[_LOS_NAMES.index(name)]
    with jax.ensure_compile_time_eval():
        return jnp.asarray(source)


def __getattr__(name: str) -> jax.Array:
    """Return a LOS table or mask as a JAX array, built on first access so import does no JAX work."""
    if name not in (*_LOS_NAMES, "_FOV_MASK", "_TOUCH_MASK"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _lazy_jax(name)


def los_visible(see_flat: jax.Array) -> jax.Array:
    """Return `(9, 9, 9)` visibility for one flattened patch.

    Input `see_flat` has shape `(729,)` with the eye cell set True. A target is visible when every interior voxel
    is see-through, every edge gate has a see-through flank, and every vertex gate has a fully see-through two-step
    path, all within the field of view.
    """
    vis_int = jnp.all(see_flat[_lazy_jax("_LOS_INTERIOR")], axis=-1)
    vis_edge = jnp.all(jnp.any(see_flat[_lazy_jax("_LOS_EDGE_GATES")], axis=-1), axis=-1)
    vis_vtx = jnp.all(jnp.any(jnp.all(see_flat[_lazy_jax("_LOS_VTX_GATES")], axis=-1), axis=-1), axis=-1)
    return (vis_int & vis_edge & vis_vtx).reshape(PATCH_SIZE, PATCH_SIZE, PATCH_SIZE) & _lazy_jax("_FOV_MASK")
