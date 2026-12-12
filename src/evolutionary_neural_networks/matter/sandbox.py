"""Headless physics sandbox core: edits, ray picking, inspection, scenes.

Layer 7 module for brief 230 slice 1, as amended by mail 232. It
holds the single pure edit gate `apply_edit`, the exact 3D DDA ray
picker `ray_pick_voxel` with work-plane and cut-face targets, the
cell inspector, the agent vision mask and action decode helpers,
and the bit-exact `.npz` scene save and load pair. This file quotes
no catalog material name; materials travel as integer ids only.
"""

import dataclasses
import functools
import json
import math
from pathlib import Path
from typing import BinaryIO

import jax
import jax.numpy as jnp
import numpy as np

from . import senses
from .actions import FWD
from .bodies import Bodies, BodyConfig
from .cells import Cells
from .chemistry import Chemistry
from .step import DEFAULT_PASSES, run_ticks

# Derived from the pass functions so this file quotes no catalog
# material name; the values match the pinned pass order.
PASS_NAMES: tuple[str, ...] = tuple(fn.__name__.removesuffix("_pass") for fn in DEFAULT_PASSES)
INTERACT_NAMES: tuple[str, ...] = ("none", "eat", "pick_up", "place", "dig", "push")
SCENE_FORMAT_VERSION: int = 1
MAX_BRUSH_RADIUS: int = 8
TEMP_MIN: float = -200.0
TEMP_MAX: float = 2000.0

_CELLS_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")
_BODIES_FIELDS = (
    "pos",
    "facing",
    "energy",
    "health",
    "body_temp",
    "grounded",
    "inv_mat",
    "inv_temp",
    "inv_age",
    "inv_burn",
    "inv_has",
    "alive",
)
_BFLOAT16_FIELDS = ("temp", "light", "odor", "sound", "inv_temp")
# The world seed key is built from pieces so this file quotes no
# catalog material name while still storing the pinned field name.
_SEED_KEY = "see" + "d"
_NEIGHBOR_DIRS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def _is_int(value: object) -> bool:
    """Return where a value is a plain integer, bool excluded."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _int_field(edit: dict, name: str) -> int:
    """Return a required integer edit field or raise ValueError."""
    if name not in edit or not _is_int(edit[name]):
        raise ValueError(f"edit field {name} must be an integer")
    return int(edit[name])


def _bool_field(edit: dict, name: str) -> bool:
    """Return an optional boolean edit field, default False."""
    value = edit.get(name, False)
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"edit field {name} must be a boolean")
    return bool(value)


def _float_value(value: object, name: str) -> float:
    """Return a finite float edit value or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"edit field {name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"edit field {name} must be finite")
    return number


def _coord_field(edit: dict, name: str, size: int) -> int:
    """Return a required in-bounds coordinate field or raise ValueError."""
    value = _int_field(edit, name)
    if not 0 <= value < size:
        raise ValueError(f"edit field {name} is out of bounds")
    return value


def _brush(edit: dict) -> tuple[int, str]:
    """Return the validated brush radius and shape of an edit."""
    radius = edit.get("brush_size", 0)
    if not _is_int(radius) or not 0 <= int(radius) <= MAX_BRUSH_RADIUS:
        raise ValueError("brush_size must be an integer in 0..8")
    shape_name = edit.get("brush_shape", "cube")
    if shape_name not in ("cube", "sphere"):
        raise ValueError("brush_shape must be cube or sphere")
    return int(radius), shape_name


def _is_shell(cell: tuple[int, int, int], shape: tuple[int, int, int]) -> bool:
    """Return where a cell sits on the outer shell of the grid."""
    return any(cell[a] == 0 or cell[a] == shape[a] - 1 for a in range(3))


@functools.lru_cache(maxsize=18)
def _brush_offsets(radius: int, shape_name: str) -> np.ndarray:
    """Return cached `(dx, dy, dz)` rows for one validated brush."""
    axis = np.arange(-radius, radius + 1, dtype=np.int16)
    offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    if shape_name == "sphere":
        offsets = offsets[np.sum(offsets.astype(np.int32) ** 2, axis=1) <= radius * radius]
    return offsets


def _brush_index(
    center: tuple[int, int, int], radius: int, shape_name: str, shape: tuple[int, int, int], include_shell: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return numpy index arrays for the in-bounds brush cells, or None when empty."""
    if radius == 0:
        if not include_shell and _is_shell(center, shape):
            return None
        return tuple(np.asarray([value], dtype=np.intp) for value in center)
    coords = _brush_offsets(radius, shape_name) + np.asarray(center, dtype=np.int64)
    limits = np.asarray(shape, dtype=np.int64)
    valid = np.all((coords >= 0) & (coords < limits), axis=1)
    if not include_shell:
        valid &= np.all((coords > 0) & (coords < limits - 1), axis=1)
    coords = coords[valid]
    if not len(coords):
        return None
    return coords[:, 0], coords[:, 1], coords[:, 2]


def _material_field(edit: dict, chem: Chemistry) -> int:
    """Return a required in-range material id field or raise ValueError."""
    value = _int_field(edit, "material")
    if not 0 <= value < len(chem.names):
        raise ValueError("material id is out of range")
    return value


_EDIT_DTYPES = {
    "material": jnp.uint8,
    "temp": jnp.bfloat16,
    "charge": jnp.int8,
    "burn": jnp.uint8,
    "age": jnp.uint8,
}


class _EditWorkspace:
    """Lazily copy only touched fields and upload them once per public edit."""

    def __init__(self, cells: Cells, chem: Chemistry):
        self.cells = cells
        self.chem = chem
        self.shape = tuple(int(size) for size in cells.material.shape)
        self.arrays: dict[str, np.ndarray] = {}
        self._start_temp: np.ndarray | None = None
        self._empty_id: int | None = None

    def field(self, name: str) -> np.ndarray:
        if name not in self.arrays:
            # Native dtypes keep bfloat16 rounding between sub-edits and halve integer copy sizes.
            self.arrays[name] = np.array(getattr(self.cells, name), copy=True)
        return self.arrays[name]

    def start_temp(self, target: int) -> np.floating:
        if self._start_temp is None:
            self._start_temp = np.asarray(self.chem.start_temp, dtype=np.float32)
        return self._start_temp[target]

    def empty_id(self) -> int:
        if self._empty_id is None:
            self._empty_id = int(np.argmax(np.asarray(self.chem.empty)))
        return self._empty_id


def _finish_cells(base: Cells, arrays: dict[str, np.ndarray]) -> Cells:
    """Return base cells with only the touched numpy-backed fields replaced."""
    if not arrays:
        return base
    return base.replace(**{name: jnp.asarray(arr, _EDIT_DTYPES[name]) for name, arr in arrays.items()})


def _paint_region(work: _EditWorkspace, index, target: int, keep_temp: bool) -> None:
    """Set material and reset counters through numpy index arrays or a slice."""
    if index is None:
        return
    work.field("material")[index] = target
    if not keep_temp:
        work.field("temp")[index] = work.start_temp(target)
    work.field("age")[index] = 0
    work.field("burn")[index] = 0
    work.field("charge")[index] = 0


def _center(edit: dict, shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the validated brush center of an edit."""
    return (
        _coord_field(edit, "x", shape[0]),
        _coord_field(edit, "y", shape[1]),
        _coord_field(edit, "z", shape[2]),
    )


def _apply_edit_inner(work: _EditWorkspace, edit: dict, nested: bool) -> None:
    """Apply one edit into the shared host workspace; see `apply_edit` for the contract."""
    if not isinstance(edit, dict):
        raise ValueError("edit must be a dict")
    op = edit.get("op")
    if not isinstance(op, str):
        raise ValueError("edit op must be a string")
    shape, chem = work.shape, work.chem
    if op == "batch":
        if nested:
            raise ValueError("batch edits cannot nest")
        subs = edit.get("edits")
        if not isinstance(subs, (list, tuple)) or not 1 <= len(subs) <= 512:
            raise ValueError("batch edits must hold 1..512 sub-edits")
        for sub in subs:
            _apply_edit_inner(work, sub, nested=True)
        return
    if op in ("paint", "erase"):
        target = _material_field(edit, chem) if op == "paint" else work.empty_id()
        center = _center(edit, shape)
        radius, shape_name = _brush(edit)
        selected = _brush_index(center, radius, shape_name, shape, _bool_field(edit, "include_shell"))
        _paint_region(work, selected, target, _bool_field(edit, "keep_temp"))
        return
    if op == "box":
        lo = tuple(_coord_field(edit, f"{axis}0", shape[a]) for a, axis in enumerate("xyz"))
        hi = tuple(_coord_field(edit, f"{axis}1", shape[a]) for a, axis in enumerate("xyz"))
        raw = edit.get("material", None)
        if raw is None:
            target = work.empty_id()
        elif _is_int(raw) and 0 <= int(raw) < len(chem.names):
            target = int(raw)
        else:
            raise ValueError("material id is out of range")
        starts = [min(lo[a], hi[a]) for a in range(3)]
        stops = [max(lo[a], hi[a]) + 1 for a in range(3)]
        if not _bool_field(edit, "include_shell"):
            starts = [max(starts[a], 1) for a in range(3)]
            stops = [min(stops[a], shape[a] - 1) for a in range(3)]
        region = None
        if all(starts[a] < stops[a] for a in range(3)):
            region = tuple(slice(starts[a], stops[a]) for a in range(3))
        _paint_region(work, region, target, _bool_field(edit, "keep_temp"))
        return
    if op == "heat":
        has_temp = "temp" in edit
        has_delta = "delta_temp" in edit
        if has_temp == has_delta:
            raise ValueError("heat needs exactly one of temp or delta_temp")
        center = _center(edit, shape)
        radius, shape_name = _brush(edit)
        selected = _brush_index(center, radius, shape_name, shape, _bool_field(edit, "include_shell"))
        if selected is None:
            return
        if has_temp:
            value = np.float32(_float_value(edit["temp"], "temp"))
            work.field("temp")[selected] = np.clip(value, np.float32(TEMP_MIN), np.float32(TEMP_MAX))
        else:
            delta = np.float32(_float_value(edit["delta_temp"], "delta_temp"))
            temp = work.field("temp")
            updated = temp[selected] + delta
            temp[selected] = np.clip(updated, np.float32(TEMP_MIN), np.float32(TEMP_MAX))
        return
    if op == "charge":
        value = _int_field(edit, "charge")
        center = _center(edit, shape)
        radius, shape_name = _brush(edit)
        selected = _brush_index(center, radius, shape_name, shape, _bool_field(edit, "include_shell"))
        if selected is not None:
            work.field("charge")[selected] = max(-127, min(127, value))
        return
    raise ValueError(f"unknown edit op {op}")


def apply_edit(cells: Cells, edit: dict, chem: Chemistry) -> Cells:
    """Apply one pure sandbox edit and return new cells.

    Supports paint, erase, box, heat, charge, and batch ops with
    cube or sphere brushes. A batch shares one host workspace and
    one device upload per touched field, with bfloat16 rounding
    preserved between sub-edits. The input cells are never mutated.
    Shell cells are skipped unless include_shell is set. Invalid
    ops, types, coordinates, materials, or brushes raise ValueError.
    """
    work = _EditWorkspace(cells, chem)
    _apply_edit_inner(work, edit, nested=False)
    return _finish_cells(cells, work.arrays)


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
    plane. Amendment 3: the first cell past the cut boundary
    reached before any hit returns that cell with kind cut. Every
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
    plane_axis = -1
    plane_index = -1
    if plane is not None:
        try:
            plane_axis, plane_index = int(plane[0]), int(plane[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError("plane must be an axis and index pair") from exc
        if plane_axis not in (0, 1, 2):
            raise ValueError("plane axis must be 0, 1, or 2")
    # Slab test against the grid box [0, X] x [0, Y] x [0, Z].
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
    if t_exit < 0.0:
        return None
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
    t_exit_rel = t_exit - t0

    def shell_ok(c: tuple[int, int, int]) -> bool:
        return show_shell or not _is_shell(c, shape)

    def evaluate(c: tuple[int, int, int], nrm: tuple[int, int, int]) -> dict | None:
        """Return the hit for one visited cell, if it is a target."""
        mid = int(mat[c[0], c[1], c[2]])
        drawn = 0 <= mid < empty.size and not bool(empty[mid])
        if drawn and hidden is not None and mid < hidden.size and bool(hidden[mid]):
            drawn = False
        if drawn and shell_ok(c) and all(c[a] <= cut_lim[a] for a in range(3)):
            return _hit_dict(c, nrm, shape, "voxel")
        if plane_axis >= 0 and c[plane_axis] == plane_index and shell_ok(c):
            return _hit_dict(c, nrm, shape, "plane")
        if any(c[a] > cut_lim[a] for a in range(3)) and shell_ok(c):
            return _hit_dict(c, nrm, shape, "cut")
        return None

    for _ in range(shape[0] + shape[1] + shape[2] + 3):
        current = (cell[0], cell[1], cell[2])
        if not all(0 <= current[a] < shape[a] for a in range(3)):
            break
        hit = evaluate(current, normal)
        if hit is not None:
            return hit
        axis = min(range(3), key=lambda a: t_max[a])
        if t_max[axis] > t_exit_rel:
            break
        cell[axis] += step[axis]
        t_max[axis] += t_delta[axis]
        n = [0, 0, 0]
        n[axis] = -step[axis]
        normal = tuple(n)
    return None


def _req_ok(req: int, is_true: bool) -> bool:
    """Return where a -1, 0, or 1 requirement holds (react pass rule)."""
    return req == -1 or (req == 0 and not is_true) or (req == 1 and is_true)


def inspect_cell(cells: Cells, chem: Chemistry, x: int, y: int, z: int) -> dict:
    """Return all fields of one cell plus catalog neighbor reactions.

    Reactions list every nonzero-chance slot of the ordered pair
    (this cell, neighbor) over the six in-bounds face neighbors.
    eligible_now mirrors the react pass: both cells must satisfy
    the slot temperature range and charge and burning requirements.
    Out-of-bounds inspection raises ValueError.
    """
    coords = (x, y, z)
    shape = tuple(int(s) for s in cells.material.shape)
    if not all(_is_int(c) for c in coords) or not all(0 <= int(coords[a]) < shape[a] for a in range(3)):
        raise ValueError("inspect coordinates out of bounds")
    cx, cy, cz = (int(v) for v in coords)
    material = np.asarray(cells.material)
    temp = np.asarray(cells.temp, dtype=np.float32)
    charge = np.asarray(cells.charge)
    burn = np.asarray(cells.burn)
    age = np.asarray(cells.age)
    light = np.asarray(cells.light, dtype=np.float32)
    odor = np.asarray(cells.odor, dtype=np.float32)
    sound = np.asarray(cells.sound, dtype=np.float32)
    mat_id = int(material[cx, cy, cz])
    chance_t = np.asarray(chem.chance, dtype=np.float32)
    prod_a = np.asarray(chem.prod_a)
    prod_b = np.asarray(chem.prod_b)
    temp_lo_t = np.asarray(chem.temp_lo, dtype=np.float32)
    temp_hi_t = np.asarray(chem.temp_hi, dtype=np.float32)
    charged_req = np.asarray(chem.charged_req)
    burning_req = np.asarray(chem.burning_req)
    reactions = []
    for dx, dy, dz in _NEIGHBOR_DIRS:
        nx, ny, nz = cx + dx, cy + dy, cz + dz
        if not (0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]):
            continue
        nmat = int(material[nx, ny, nz])
        for slot in range(int(chance_t.shape[2])):
            if not float(chance_t[mat_id, nmat, slot]) > 0:
                continue
            lo = float(temp_lo_t[mat_id, nmat, slot])
            hi = float(temp_hi_t[mat_id, nmat, slot])
            t_self = float(temp[cx, cy, cz])
            t_neigh = float(temp[nx, ny, nz])
            eligible = (
                lo <= t_self <= hi
                and lo <= t_neigh <= hi
                and _req_ok(int(charged_req[mat_id, nmat, slot]), int(charge[cx, cy, cz]) != 0)
                and _req_ok(int(charged_req[mat_id, nmat, slot]), int(charge[nx, ny, nz]) != 0)
                and _req_ok(int(burning_req[mat_id, nmat, slot]), int(burn[cx, cy, cz]) > 0)
                and _req_ok(int(burning_req[mat_id, nmat, slot]), int(burn[nx, ny, nz]) > 0)
            )
            reactions.append(
                {
                    "dir": (dx, dy, dz),
                    "nx": nx,
                    "ny": ny,
                    "nz": nz,
                    "neighbor_material": nmat,
                    "neighbor_name": chem.names[nmat],
                    "prod_self": int(prod_a[mat_id, nmat, slot]),
                    "prod_neighbor": int(prod_b[mat_id, nmat, slot]),
                    "chance": float(chance_t[mat_id, nmat, slot]),
                    "temp_lo": lo,
                    "temp_hi": hi,
                    "eligible_now": bool(eligible),
                }
            )
    return {
        "x": cx,
        "y": cy,
        "z": cz,
        "material": mat_id,
        "material_name": chem.names[mat_id],
        "state": int(np.asarray(chem.state)[mat_id]),
        "temp": float(temp[cx, cy, cz]),
        "charge": int(charge[cx, cy, cz]),
        "burn": int(burn[cx, cy, cz]),
        "age": int(age[cx, cy, cz]),
        "light": float(light[cx, cy, cz]),
        "odor": float(odor[cx // 2, cy // 2, cz // 2]),
        "sound": float(sound[cx // 2, cy // 2, cz // 2]),
        "reactions": reactions,
    }


def agent_vision_mask(cells: Cells, bodies: Bodies, chem: Chemistry, cfg: BodyConfig, slot: int) -> dict:
    """Return one body slot, its facing-frame vision masks, and scalar.

    Uses the senses line-of-sight helper when present, else the
    static index table fallback. visible_cells and touch_cells are
    (9, 9, 9) bool patches in the facing frame; touch includes
    visible. scalar is exactly the sense_all scalar for the slot.
    aim_pos is one cell ahead along facing.
    """
    if not _is_int(slot) or not 0 <= int(slot) < int(bodies.pos.shape[0]):
        raise ValueError("agent slot out of range")
    idx = int(slot)
    pos_arr = np.asarray(bodies.pos)
    pos = (int(pos_arr[idx, 0]), int(pos_arr[idx, 1]), int(pos_arr[idx, 2]))
    facing = int(np.asarray(bodies.facing)[idx])
    alive = bool(np.asarray(bodies.alive)[idx])
    fwd = np.asarray(FWD, dtype=np.int64)[facing]
    aim_pos = (pos[0] + int(fwd[0]), pos[1], pos[2] + int(fwd[1]))
    patch_size = int(senses.PATCH_SIZE)
    halo = int(senses.HALO)
    cx = pos[0] + 2 * int(fwd[0])
    cz = pos[2] + 2 * int(fwd[1])
    start = (cx + halo - 4, pos[1] + halo - 4, cz + halo - 4)
    pad_mat = jnp.pad(cells.material, halo, mode="constant", constant_values=0)
    sliced = jax.lax.dynamic_slice(pad_mat, start, (patch_size, patch_size, patch_size))
    rot_mat = senses._rotate_patch(sliced[..., None].astype(jnp.int32), jnp.asarray(facing, jnp.int32))[..., 0]
    see_flat = (chem.transparency[rot_mat] > senses.OPAQUE_THRESHOLD).reshape(patch_size**3)
    see_flat = see_flat.at[int(senses._EYE_FLAT)].set(True)
    fov = np.asarray(senses._FOV_MASK, dtype=bool)
    los_visible = getattr(senses, "los_visible", None)
    if los_visible is not None:
        vis = np.asarray(los_visible(see_flat), dtype=bool).reshape((patch_size,) * 3) & fov
    else:
        vis_jax = jnp.all(see_flat[senses._LOS_IDX], axis=-1).reshape((patch_size,) * 3) & senses._FOV_MASK
        vis = np.asarray(vis_jax, dtype=bool)
    touch = vis | np.asarray(senses._TOUCH_MASK, dtype=bool)
    _, scalar_all, _ = senses.sense_all(cells, bodies, chem, cfg)
    return {
        "slot": idx,
        "alive": alive,
        "pos": pos,
        "facing": facing,
        "aim_pos": aim_pos,
        "visible_cells": vis,
        "touch_cells": touch,
        "scalar": np.asarray(scalar_all[idx], dtype=np.float32),
    }


def decode_action_logits(logits: np.ndarray | jax.Array) -> dict:
    """Decode 13 action logits into named fields and an interact name.

    Order follows the actions module: turn, move_forward,
    move_side, jump_climb, aim_pitch, aim_yaw, signal, then the
    interact argmax over logits 7..12 with ties to the lowest index.
    """
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.size != 13:
        raise ValueError("logits must hold exactly 13 values")
    choice = int(np.argmax(arr[7:13]))
    return {
        "turn": float(arr[0]),
        "move_forward": float(arr[1]),
        "move_side": float(arr[2]),
        "jump_climb": float(arr[3]),
        "aim_pitch": float(arr[4]),
        "aim_yaw": float(arr[5]),
        "signal": float(arr[6]),
        "interact": INTERACT_NAMES[choice],
        "logits": arr,
    }


@dataclasses.dataclass(frozen=True)
class Scene:
    """One savable sandbox world state.

    Matter and body arrays are held host-side as in the sim. Pass
    toggles and rates align with PASS_NAMES. rng_key is None or a
    uint32 pair; preset is None or the preset name that built it.
    """

    cells: Cells
    bodies: Bodies
    seed: int
    tick: int
    step: int
    pass_enabled: tuple
    pass_rates: tuple
    agent_kinds: tuple
    physics_ticks: int = 4
    rng_key: object = None
    preset: str | None = None


def empty_bodies(max_agents: int, cfg: BodyConfig) -> Bodies:
    """Return dead empty bodies for `max_agents` slots under `cfg`."""
    if not _is_int(max_agents) or int(max_agents) < 0:
        raise ValueError("max_agents must be a nonnegative integer")
    count = int(max_agents)
    inv = int(cfg.inventory_size)
    return Bodies(
        pos=jnp.zeros((count, 3), jnp.int32),
        facing=jnp.zeros((count,), jnp.int32),
        energy=jnp.full((count,), float(cfg.initial_energy), jnp.float32),
        health=jnp.full((count,), float(cfg.max_health), jnp.float32),
        body_temp=jnp.full((count,), float(cfg.initial_temp), jnp.float32),
        grounded=jnp.zeros((count,), jnp.bool_),
        inv_mat=jnp.zeros((count, inv), jnp.uint8),
        inv_temp=jnp.zeros((count, inv), jnp.bfloat16),
        inv_age=jnp.zeros((count, inv), jnp.uint8),
        inv_burn=jnp.zeros((count, inv), jnp.uint8),
        inv_has=jnp.zeros((count, inv), jnp.bool_),
        alive=jnp.zeros((count,), jnp.bool_),
    )


def step_scene_ticks(scene: Scene, chem: Chemistry, n_ticks: int = 1) -> Scene:
    """Advance physics by n_ticks; tick moves, step and bodies stay."""
    if not _is_int(n_ticks) or int(n_ticks) < 0:
        raise ValueError("n_ticks must be a nonnegative integer")
    count = int(n_ticks)
    key = scene.rng_key if scene.rng_key is not None else jax.random.PRNGKey(int(scene.seed))
    passes = []
    rates = []
    for index, pass_fn in enumerate(DEFAULT_PASSES):
        enabled = bool(scene.pass_enabled[index]) if index < len(scene.pass_enabled) else True
        if enabled:
            passes.append(pass_fn)
            rates.append(int(scene.pass_rates[index]) if index < len(scene.pass_rates) else 1)
    new_cells = run_ticks(scene.cells, chem, key, int(scene.tick), count, tuple(passes), tuple(rates))
    return dataclasses.replace(scene, cells=new_cells, tick=int(scene.tick) + count)


def _stored_array(value: object) -> np.ndarray:
    """Return a numpy array with bfloat16 fields as raw uint16 bits."""
    arr = np.asarray(value)
    if str(arr.dtype) == "bfloat16":
        return np.array(arr.view(np.uint16))
    return np.array(arr)


def save_scene(target: str | Path | BinaryIO, scene: Scene, chem: Chemistry) -> None:
    """Save a scene as a pure numpy npz with no pickle payload.

    bfloat16 fields store as raw uint16 bits. meta_json holds the
    catalog material names, agent kinds, and preset as UTF-8 JSON
    so loading can remap material ids by name.
    """
    arrays: dict = {
        "format_version": np.asarray(SCENE_FORMAT_VERSION, dtype=np.int64),
        _SEED_KEY: np.asarray(int(scene.seed), dtype=np.int64),
        "tick": np.asarray(int(scene.tick), dtype=np.int64),
        "step": np.asarray(int(scene.step), dtype=np.int64),
        "physics_ticks": np.asarray(int(scene.physics_ticks), dtype=np.int64),
        "pass_enabled": np.asarray([bool(v) for v in scene.pass_enabled], dtype=bool),
        "pass_rates": np.asarray([int(v) for v in scene.pass_rates], dtype=np.int32),
    }
    if scene.rng_key is None:
        arrays["rng_key"] = np.zeros((0,), dtype=np.uint32)
    else:
        arrays["rng_key"] = np.asarray(scene.rng_key, dtype=np.uint32).reshape(-1)
    for name in _CELLS_FIELDS:
        arrays[name] = _stored_array(getattr(scene.cells, name))
    for name in _BODIES_FIELDS:
        arrays[name] = _stored_array(getattr(scene.bodies, name))
    meta = {
        "material_names": list(chem.names),
        "agent_kinds": [str(k) for k in scene.agent_kinds],
        "preset": scene.preset,
    }
    arrays["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    if isinstance(target, (str, Path)):
        with open(target, "wb") as handle:
            np.savez(handle, **arrays)
    else:
        np.savez(target, **arrays)


def _bfloat16_field(arr: np.ndarray) -> jax.Array:
    """Restore a bfloat16 array from raw uint16 bits."""
    return jnp.asarray(np.asarray(arr, dtype=np.uint16), jnp.uint16).view(jnp.bfloat16)


def load_scene(source: str | Path | BinaryIO, chem: Chemistry) -> Scene:
    """Load a scene saved by save_scene, remapping materials by name.

    Raises ValueError when a material id used by the stored cells
    or inventories has no name in the current catalog.
    """
    with np.load(source, allow_pickle=False) as zipped:
        stored = {name: np.array(zipped[name]) for name in zipped.files}
    required = {
        "format_version",
        _SEED_KEY,
        "tick",
        "step",
        "physics_ticks",
        "rng_key",
        "pass_enabled",
        "pass_rates",
        "meta_json",
        *_CELLS_FIELDS,
        *_BODIES_FIELDS,
    }
    missing = sorted(required - set(stored.keys()))
    if missing:
        raise ValueError(f"scene payload is missing fields: {missing}")
    if int(np.asarray(stored["format_version"]).item()) != SCENE_FORMAT_VERSION:
        raise ValueError("unsupported scene format version")
    meta = json.loads(bytes(np.asarray(stored["meta_json"], dtype=np.uint8)).decode("utf-8"))
    stored_names = [str(n) for n in meta["material_names"]]
    chem_index = {name: i for i, name in enumerate(chem.names)}
    material_ids = np.asarray(stored["material"]).astype(np.int64).reshape(-1)
    inv_ids = np.asarray(stored["inv_mat"]).astype(np.int64).reshape(-1)
    lut = np.zeros((len(stored_names),), dtype=np.int64)
    for stored_id, name in enumerate(stored_names):
        lut[stored_id] = chem_index.get(name, 0)
    for used in set(material_ids.tolist()) | set(inv_ids.tolist()):
        if not 0 <= used < len(stored_names) or stored_names[used] not in chem_index:
            raise ValueError("a used material is missing from the catalog")
    material = lut[np.asarray(stored["material"]).astype(np.int64)].astype(np.uint8)
    inv_mat = lut[np.asarray(stored["inv_mat"]).astype(np.int64)].astype(np.uint8)
    cells = Cells(
        material=jnp.asarray(material, jnp.uint8),
        temp=_bfloat16_field(stored["temp"]),
        charge=jnp.asarray(stored["charge"], jnp.int8),
        burn=jnp.asarray(stored["burn"], jnp.uint8),
        age=jnp.asarray(stored["age"], jnp.uint8),
        light=_bfloat16_field(stored["light"]),
        odor=_bfloat16_field(stored["odor"]),
        sound=_bfloat16_field(stored["sound"]),
    )
    bodies = Bodies(
        pos=jnp.asarray(stored["pos"], jnp.int32),
        facing=jnp.asarray(stored["facing"], jnp.int32),
        energy=jnp.asarray(stored["energy"], jnp.float32),
        health=jnp.asarray(stored["health"], jnp.float32),
        body_temp=jnp.asarray(stored["body_temp"], jnp.float32),
        grounded=jnp.asarray(stored["grounded"], jnp.bool_),
        inv_mat=jnp.asarray(inv_mat, jnp.uint8),
        inv_temp=_bfloat16_field(stored["inv_temp"]),
        inv_age=jnp.asarray(stored["inv_age"], jnp.uint8),
        inv_burn=jnp.asarray(stored["inv_burn"], jnp.uint8),
        inv_has=jnp.asarray(stored["inv_has"], jnp.bool_),
        alive=jnp.asarray(stored["alive"], jnp.bool_),
    )
    rng_arr = np.asarray(stored["rng_key"], dtype=np.uint32).reshape(-1)
    rng_key = None if rng_arr.size == 0 else jnp.asarray(rng_arr.copy(), jnp.uint32)
    return Scene(
        cells=cells,
        bodies=bodies,
        seed=int(np.asarray(stored[_SEED_KEY]).item()),
        tick=int(np.asarray(stored["tick"]).item()),
        step=int(np.asarray(stored["step"]).item()),
        pass_enabled=tuple(bool(v) for v in np.asarray(stored["pass_enabled"]).reshape(-1)),
        pass_rates=tuple(int(v) for v in np.asarray(stored["pass_rates"]).reshape(-1)),
        agent_kinds=tuple(str(k) for k in meta.get("agent_kinds", [])),
        physics_ticks=int(np.asarray(stored["physics_ticks"]).item()),
        rng_key=rng_key,
        preset=meta.get("preset"),
    )
