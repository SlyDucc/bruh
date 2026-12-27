"""Show line of sight and touch in the viewer's unpooled 9 by 9 by 9 patch."""

import math
from fractions import Fraction
from functools import cache
from itertools import permutations

import numpy as np
import torch

PATCH_SIZE = 9
_EYE = (2, 4, 4)


def _flat(cell) -> int:
    """Return the flat patch index of one `(f, u, r)` cell."""
    return (cell[0] * PATCH_SIZE + cell[1]) * PATCH_SIZE + cell[2]


_EYE_FLAT = _flat(_EYE)


def _trace_ray_voxels(delta):
    """Return `(events, crossings, voxels)` for one eye-to-cell segment.

    Crossing times group by exact Fraction value; each sub-interval
    midpoint maps to the interior voxel the segment passes through.
    """
    center = tuple(Fraction(2 * coord + 1, 2) for coord in _EYE)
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
def _build_los_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    return (
        torch.as_tensor(interior, device=device),
        torch.as_tensor(edge_gates, device=device),
        torch.as_tensor(vtx_gates, device=device),
    )


_FOV_MASK = (torch.arange(PATCH_SIZE, device="cpu")[:, None, None] >= _EYE[0]).expand((PATCH_SIZE,) * 3)
_TOUCH_MASK = torch.zeros((PATCH_SIZE,) * 3, device="cpu", dtype=torch.bool)
_TOUCH_MASK[1:4, 4, 4] = True
_TOUCH_MASK[2, 3:6, 4] = True
_TOUCH_MASK[2, 4, 3:6] = True


def los_visible(see_flat: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Mark visible cells in a flattened transparency patch with the eye set to transparent."""
    see = torch.from_numpy(see_flat) if isinstance(see_flat, np.ndarray) else see_flat
    interior, edges, vertices = _build_los_tables(see.device)
    clear = see[interior].all(-1)
    edge_open = see[edges].any(-1).all(-1)
    vertex_open = see[vertices].all(-1).any(-1).all(-1)
    return (clear & edge_open & vertex_open).reshape((PATCH_SIZE,) * 3) & _FOV_MASK.to(see.device)
