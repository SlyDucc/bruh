"""Headless sandbox ray picking: the exact 3D DDA voxel picker.

Layer 7 module. It
holds `ray_pick_voxel`, an Amanatides and Woo DDA walk with work
plane and cut face targets, split into slab intersection, DDA
initialisation, and single step stages.
"""

import dataclasses
import math

import numpy as np

from .edits import _is_shell


def _vec3(value: object, name: str) -> tuple[float, float, float]:
    """Return a finite float triple or raise ValueError."""
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric triple") from exc
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise ValueError(f"{name} must be a finite numeric triple")
    return items


def _hit_dict(cell: tuple[int, int, int], normal: tuple[int, int, int], shape, kind: str) -> dict:
    """Build a ray hit dict with the entered-face adjacent rule."""
    adjacent = None
    if normal != (0, 0, 0):
        cand = (cell[0] + normal[0], cell[1] + normal[1], cell[2] + normal[2])
        if all(0 <= cand[a] < shape[a] for a in range(3)):
            adjacent = cand
    return {"x": cell[0], "y": cell[1], "z": cell[2], "normal": normal, "adjacent": adjacent, "kind": kind}


def _intersect_bounds(
    org: tuple[float, float, float], dirv: tuple[float, float, float], shape: tuple[int, int, int]
) -> tuple[float, float, int] | None:
    """Return slab entry and exit t with the entry axis, or None on a miss.

    Slab test against the grid box [0, X] x [0, Y] x [0, Z].
    """
    t_enter = -math.inf
    t_exit = math.inf
    enter_axis = -1
    for a in range(3):
        if dirv[a] == 0.0:
            if org[a] < 0.0 or org[a] > shape[a]:
                return None
            continue
        t1 = (0.0 - org[a]) / dirv[a]
        t2 = (shape[a] - org[a]) / dirv[a]
        lo, hi = (t1, t2) if t1 <= t2 else (t2, t1)
        if lo > t_enter:
            t_enter = lo
            enter_axis = a
        t_exit = min(t_exit, hi)
    if t_enter > t_exit:
        return None
    return t_enter, t_exit, enter_axis


@dataclasses.dataclass
class _DdaState:
    """Mutable DDA walk state over one ray."""

    cell: list[int]
    step: list[int]
    t_delta: list[float]
    t_max: list[float]
    normal: tuple[int, int, int]
    t_exit_rel: float


def _init_dda(
    org: tuple[float, float, float],
    dirv: tuple[float, float, float],
    shape: tuple[int, int, int],
    t_enter: float,
    t_exit: float,
    enter_axis: int,
) -> _DdaState:
    """Return the DDA state at the first cell inside the grid box."""
    inside = t_enter <= 0.0
    t0 = 0.0 if inside else t_enter
    start = org if inside else tuple(org[a] + dirv[a] * t_enter for a in range(3))
    cell = [min(max(math.floor(start[a]), 0), shape[a] - 1) for a in range(3)]
    step = [0, 0, 0]
    t_delta = [math.inf, math.inf, math.inf]
    t_max = [math.inf, math.inf, math.inf]
    for a in range(3):
        if dirv[a] > 0:
            step[a] = 1
            t_delta[a] = 1.0 / dirv[a]
            t_max[a] = ((cell[a] + 1) - start[a]) / dirv[a]
        elif dirv[a] < 0:
            step[a] = -1
            t_delta[a] = -1.0 / dirv[a]
            t_max[a] = (cell[a] - start[a]) / dirv[a]
    if inside:
        normal: tuple[int, int, int] = (0, 0, 0)
    else:
        n = [0, 0, 0]
        n[enter_axis] = -step[enter_axis]
        normal = tuple(n)
    return _DdaState(cell=cell, step=step, t_delta=t_delta, t_max=t_max, normal=normal, t_exit_rel=t_exit - t0)


def _step_dda(state: _DdaState) -> bool:
    """Advance one cell; return False when the exit plane is passed."""
    axis = min(range(3), key=lambda a: state.t_max[a])
    if state.t_max[axis] > state.t_exit_rel:
        return False
    state.cell[axis] += state.step[axis]
    state.t_max[axis] += state.t_delta[axis]
    n = [0, 0, 0]
    n[axis] = -state.step[axis]
    state.normal = tuple(n)
    return True


@dataclasses.dataclass(frozen=True)
class _PickContext:
    """Static pick inputs shared by every visited cell evaluation."""

    material: np.ndarray
    empty: np.ndarray
    hidden: np.ndarray | None
    shape: tuple[int, int, int]
    cut_lim: tuple[int, int, int]
    plane_axis: int
    plane_index: int
    show_shell: bool


def _is_past(c: tuple[int, int, int], ctx: _PickContext) -> bool:
    """Return whether the cut hides this cell."""
    return any(c[a] > ctx.cut_lim[a] for a in range(3))


def _comes_from_visible(c: tuple[int, int, int], nrm: tuple[int, int, int], ctx: _PickContext) -> bool:
    """Return whether the ray came from a cell that the cut shows. A ray from outside goes on to the cut face."""
    last = tuple(c[a] + nrm[a] for a in range(3))
    return last != c and all(0 <= last[a] < ctx.shape[a] for a in range(3)) and not _is_past(last, ctx)


def _evaluate_cell(ctx: _PickContext, c: tuple[int, int, int], nrm: tuple[int, int, int]) -> dict | None:
    """Return the hit for one visited cell, if it is a target."""
    mid = int(ctx.material[c[0], c[1], c[2]])
    drawn = 0 <= mid < ctx.empty.size and not bool(ctx.empty[mid])
    if drawn and ctx.hidden is not None and mid < ctx.hidden.size and bool(ctx.hidden[mid]):
        drawn = False
    shell_ok = ctx.show_shell or not _is_shell(c, ctx.shape)
    if drawn and shell_ok and all(c[a] <= ctx.cut_lim[a] for a in range(3)):
        return _hit_dict(c, nrm, ctx.shape, "voxel")
    if ctx.plane_axis >= 0 and c[ctx.plane_axis] == ctx.plane_index and shell_ok:
        return _hit_dict(c, nrm, ctx.shape, "plane")
    if shell_ok and _is_past(c, ctx) and _comes_from_visible(c, nrm, ctx):
        return _hit_dict(c, nrm, ctx.shape, "cut")
    return None


def _pick_context(
    mat: np.ndarray,
    empty: np.ndarray,
    hidden: np.ndarray | None,
    shape: tuple[int, int, int],
    cut_lim: tuple[int, int, int],
    plane_axis: int,
    plane_index: int,
    show_shell: bool,
) -> _PickContext:
    """Return the pick context for one ray from its validated plane pair."""
    return _PickContext(
        material=mat,
        empty=empty,
        hidden=hidden,
        shape=shape,
        cut_lim=cut_lim,
        plane_axis=plane_axis,
        plane_index=plane_index,
        show_shell=show_shell,
    )


def _plane_pair(plane: tuple[int, int] | None) -> tuple[int, int]:
    """Return the validated plane axis and index, or (-1, -1) when absent."""
    if plane is None:
        return -1, -1
    try:
        plane_axis, plane_index = int(plane[0]), int(plane[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("plane must be an axis and index pair") from exc
    if plane_axis not in (0, 1, 2):
        raise ValueError("plane axis must be 0, 1, or 2")
    return plane_axis, plane_index


def ray_pick_voxel(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    material: np.ndarray,
    empty_mask: np.ndarray,
    *,
    show_shell: bool = False,
    cut: tuple[int, int, int] | None = None,
    hidden_mask: np.ndarray | None = None,
    plane: tuple[int, int] | None = None,
) -> dict | None:
    """Pick the first voxel, plane cell, or cut cell along a ray.

    Exact Amanatides and Woo DDA over the grid box. A cell is a
    voxel hit when it lies inside the cut limits, passes the shell
    rule, and holds a drawn material. Amendment 2: the first plane
    cell reached before any voxel hit returns that cell with kind
    plane. Amendment 3: when the ray leaves the visible cells through
    the cut before any hit, the first cell past the cut has kind cut.
    A ray that starts in the hidden cells goes on to the cut face. Every
    hit carries x, y, z, normal, adjacent, and kind.
    """
    org = _vec3(origin, "origin")
    dirv = _vec3(direction, "direction")
    if dirv == (0.0, 0.0, 0.0):
        return None
    mat = np.asarray(material)
    if mat.ndim != 3:
        raise ValueError("material must be a 3D array")
    shape = tuple(int(s) for s in mat.shape)
    empty = np.asarray(empty_mask, dtype=bool).reshape(-1)
    hidden = None if hidden_mask is None else np.asarray(hidden_mask, dtype=bool).reshape(-1)
    cut_lim = tuple(shape[a] - 1 for a in range(3)) if cut is None else tuple(int(c) for c in cut)
    if len(cut_lim) != 3:
        raise ValueError("cut must be a triple")
    plane_axis, plane_index = _plane_pair(plane)
    bounds = _intersect_bounds(org, dirv, shape)
    if bounds is None:
        return None
    t_enter, t_exit, enter_axis = bounds
    if t_exit < 0.0:
        return None
    state = _init_dda(org, dirv, shape, t_enter, t_exit, enter_axis)
    ctx = _pick_context(mat, empty, hidden, shape, cut_lim, plane_axis, plane_index, show_shell)
    for _ in range(shape[0] + shape[1] + shape[2] + 3):
        current = (state.cell[0], state.cell[1], state.cell[2])
        if not all(0 <= current[a] < shape[a] for a in range(3)):
            break
        hit = _evaluate_cell(ctx, current, state.normal)
        if hit is not None:
            return hit
        if not _step_dda(state):
            break
    return None
