"""Headless sandbox edits: the single pure edit gate over painted cells.

Layer 7 module. It
holds `apply_edit` with its per-op handlers for paint, erase, box,
heat, charge, and batch, sharing one lazily copied host workspace
per public edit. This file quotes no catalog material name;
materials travel as integer ids only.
"""

import functools
import math

import jax.numpy as jnp
import numpy as np

from ..cells import Cells
from ..chemistry import Chemistry
from ..flow import refresh_flow

MAX_BRUSH_RADIUS: int = 8
TEMP_MIN: float = -200.0
TEMP_MAX: float = 2000.0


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
    "dig_progress": jnp.uint8,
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
    if work.cells.dig_progress is not None:
        work.field("dig_progress")[index] = 0
    work.field("burn")[index] = 0
    work.field("charge")[index] = 0


def _center(edit: dict, shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the validated brush center of an edit."""
    return (
        _coord_field(edit, "x", shape[0]),
        _coord_field(edit, "y", shape[1]),
        _coord_field(edit, "z", shape[2]),
    )


def _op_batch(work: _EditWorkspace, edit: dict, nested: bool) -> None:
    """Apply a batch of sub-edits into the shared workspace."""
    if nested:
        raise ValueError("batch edits cannot nest")
    subs = edit.get("edits")
    if not isinstance(subs, (list, tuple)) or not 1 <= len(subs) <= 512:
        raise ValueError("batch edits must hold 1..512 sub-edits")
    for sub in subs:
        _apply_edit_inner(work, sub, nested=True)


def _op_paint(work: _EditWorkspace, edit: dict, erase: bool) -> None:
    """Apply a paint or erase brush edit into the shared workspace."""
    target = work.empty_id() if erase else _material_field(edit, work.chem)
    center = _center(edit, work.shape)
    radius, shape_name = _brush(edit)
    selected = _brush_index(center, radius, shape_name, work.shape, _bool_field(edit, "include_shell"))
    _paint_region(work, selected, target, _bool_field(edit, "keep_temp"))


def _op_box(work: _EditWorkspace, edit: dict) -> None:
    """Apply a box fill edit into the shared workspace."""
    shape, chem = work.shape, work.chem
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


def _op_heat(work: _EditWorkspace, edit: dict) -> None:
    """Apply a heat edit into the shared workspace."""
    has_temp = "temp" in edit
    has_delta = "delta_temp" in edit
    if has_temp == has_delta:
        raise ValueError("heat needs exactly one of temp or delta_temp")
    center = _center(edit, work.shape)
    radius, shape_name = _brush(edit)
    selected = _brush_index(center, radius, shape_name, work.shape, _bool_field(edit, "include_shell"))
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


def _op_charge(work: _EditWorkspace, edit: dict) -> None:
    """Apply a charge edit into the shared workspace."""
    value = _int_field(edit, "charge")
    center = _center(edit, work.shape)
    radius, shape_name = _brush(edit)
    selected = _brush_index(center, radius, shape_name, work.shape, _bool_field(edit, "include_shell"))
    if selected is not None:
        work.field("charge")[selected] = max(-127, min(127, value))


def _apply_edit_inner(work: _EditWorkspace, edit: dict, nested: bool = False) -> None:
    """Apply one edit into the shared host workspace; see `apply_edit` for the contract."""
    if not isinstance(edit, dict):
        raise ValueError("edit must be a dict")
    op = edit.get("op")
    if not isinstance(op, str):
        raise ValueError("edit op must be a string")
    if op == "batch":
        _op_batch(work, edit, nested)
    elif op == "paint":
        _op_paint(work, edit, erase=False)
    elif op == "erase":
        _op_paint(work, edit, erase=True)
    elif op == "box":
        _op_box(work, edit)
    elif op == "heat":
        _op_heat(work, edit)
    elif op == "charge":
        _op_charge(work, edit)
    else:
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
    result = _finish_cells(cells, work.arrays)
    return refresh_flow(result, chem, (result.material != cells.material) | (result.temp != cells.temp))
