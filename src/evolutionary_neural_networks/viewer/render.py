"""Viewer payload encoding for the material world.

This module converts a `WorldState` and its `Chemistry` into compact, strict-JSON-safe dictionaries for the browser
viewer. Material arrays use axis order `(X, Y, Z)`. Serialized binary arrays use C-contiguous `[z, y, x]` order for
3D fields and `[z, x]` order for 2D top-view fields, base64 encoded as ASCII text, so the browser can slice one
depth `z` at a time. Overlay fields keep their quantization bounds (`lo`, `hi`) in the payload.
"""

from __future__ import annotations

import base64
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from evolutionary_neural_networks.sim_adapter.agents.bodies import Bodies
from evolutionary_neural_networks.sim_adapter.agents.textures import NEUTRAL, SIDE, atlas
from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import as_numpy

if TYPE_CHECKING:
    from evolutionary_neural_networks.scenarios.world import WorldState

OVERLAY_NAMES: tuple[str, ...] = ("temp", "light", "odor", "sound")

# State codes match `chem.state` (schema: solid 0, powder 1, liquid 2, gas 3).
STATE_NAMES: tuple[str, ...] = ("solid", "powder", "liquid", "gas")


def palette_info(chem: Chemistry) -> dict:
    """Return static catalog metadata for the viewer info payload.

    `colors` holds one `[r, g, b]` triple per material id. `states`
    holds the `chem.state` code per material, in 0..3 matching
    `STATE_NAMES`. `empty` marks materials tagged empty in the catalog.
    `textures` stores one base64-encoded array of grayscale faces in material order.
    """
    return {
        "names": list(chem.names),
        "colors": as_numpy(chem.color, dtype=np.uint8).tolist(),
        "states": as_numpy(chem.state, dtype=np.int32).tolist(),
        "empty": as_numpy(chem.empty, dtype=bool).tolist(),
        "textures": {
            "side": SIDE,
            "neutral": NEUTRAL,
            "data": base64.b64encode(atlas(chem.names)).decode("ascii"),
        },
    }


def quantize_field(
    arr: np.ndarray | torch.Tensor, lo: float | None = None, hi: float | None = None
) -> tuple[np.ndarray, float, float]:
    """Map a numeric field linearly to uint8 values in 0..255.

    Bounds come from the finite entries when not given (0.0 when the
    field holds no finite entry). Non-finite entries become `lo`
    before clamping to `[lo, hi]`. A flat range (`hi - lo <= 1e-12`)
    quantizes to zeros. Returns `(values, lo, hi)` with the shape of
    `arr`.
    """
    values = as_numpy(arr, dtype=np.float32)
    finite = np.isfinite(values)
    if lo is None or hi is None:
        finite_lo = float(values[finite].min()) if finite.any() else 0.0
        finite_hi = float(values[finite].max()) if finite.any() else 0.0
        if lo is None:
            lo = finite_lo
        if hi is None:
            hi = finite_hi
    lo_f = float(lo)
    hi_f = float(hi)
    if hi_f - lo_f <= 1e-12:
        return np.zeros(values.shape, dtype=np.uint8), lo_f, hi_f
    cleaned = np.where(finite, values, np.float32(lo_f))
    clipped = np.clip(cleaned, lo_f, hi_f)
    scaled = np.rint((clipped - lo_f) / (hi_f - lo_f) * 255.0)
    return scaled.astype(np.uint8), lo_f, hi_f


def top_view(material: np.ndarray, empty_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pick the topmost non-empty interior cell of each (x, z) column.

    The scan covers `y` from 0 to `Y - 2`, so a solid shell on the top
    row `y = Y - 1` never hides the interior. A column whose interior
    is all empty falls back to `y = 0`. Returns `(top_material,
    top_y)`, both `(X, Z)` uint8 arrays.
    """
    cells = as_numpy(material, dtype=np.uint8)
    empty = as_numpy(empty_mask, dtype=bool)
    interior = cells[:, :-1, :] if cells.shape[1] >= 2 else cells
    non_empty = ~empty[interior]
    has = non_empty.any(axis=1)
    from_top = np.argmax(non_empty[:, ::-1, :], axis=1)
    top_y = np.where(has, interior.shape[1] - 1 - from_top, 0).astype(np.uint8)
    top_material = np.take_along_axis(interior, top_y[:, None, :].astype(np.intp), axis=1)[:, 0, :]
    return top_material.astype(np.uint8, copy=False), top_y


def _rounded_floats(values: np.ndarray | torch.Tensor) -> list[float]:
    """Return finite floats rounded to 2 decimals; non-finite become 0.0."""
    arr = as_numpy(values, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return np.round(arr, 2).tolist()


def encode_agents(bodies: Bodies) -> dict:
    """Encode every agent slot as strict-JSON lists.

    Dead slots stay in place because the slot index is the identity.
    Vital signs round to 2 decimals. Keep fractional positions precise for the camera and pointer.
    `facing` is in 0..3 (0 = +x, 1 = +z, 2 = -x, 3 = -z). Inventory
    fields read the top filled slot, or report empty when there is no slot.
    """
    pos = as_numpy(bodies.pos, dtype=np.int32)
    count = int(pos.shape[0])
    inv_has_arr = as_numpy(bodies.inv_has, dtype=bool)
    inv_mat_arr = as_numpy(bodies.inv_mat, dtype=np.int32)
    if inv_has_arr.ndim == 2 and inv_has_arr.shape[1] > 0:
        inv_has = inv_has_arr.any(axis=1).tolist()
        top = np.where(inv_has_arr.any(axis=1), inv_has_arr.shape[1] - 1 - np.argmax(inv_has_arr[:, ::-1], axis=1), 0)
        inv_mat = inv_mat_arr[np.arange(count), top].tolist()
        inv_count = inv_has_arr.sum(axis=1).tolist()
    else:
        inv_has = [False] * count
        inv_mat = [0] * count
        inv_count = [0] * count
    pose = None
    if bodies.pose is not None:
        motion = as_numpy(bodies.pose, dtype=np.float32)[:, :9]
        pose = np.where(np.isfinite(motion), motion, 0.0).tolist()
    return {
        "pose": pose,
        "slot": list(range(count)),
        "alive": as_numpy(bodies.alive, dtype=bool).tolist(),
        "x": pos[:, 0].tolist(),
        "y": pos[:, 1].tolist(),
        "z": pos[:, 2].tolist(),
        "facing": as_numpy(bodies.facing, dtype=np.int32).tolist(),
        "energy": _rounded_floats(bodies.energy),
        "health": _rounded_floats(bodies.health),
        "oxygen": [1.0] * count if bodies.oxygen is None else _rounded_floats(bodies.oxygen),
        "body_temp": _rounded_floats(bodies.body_temp),
        "grounded": as_numpy(bodies.grounded, dtype=bool).tolist(),
        "inv_has": inv_has,
        "inv_mat": inv_mat,
        "inv_count": inv_count,
    }


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _overlay_bounds(name: str, values: np.ndarray) -> tuple[float, float]:
    """Return quantization bounds for one overlay field.

    Temperature spans at least 0.0 to 100.0 degrees. The other fields
    span at least 0.0 to 1.0. A field with no finite entry keeps the
    default span.
    """
    finite = np.isfinite(values)
    if name == "temp":
        if finite.any():
            return min(0.0, float(values[finite].min())), max(100.0, float(values[finite].max()))
        return 0.0, 100.0
    hi = max(1.0, float(values[finite].max())) if finite.any() else 1.0
    return 0.0, hi


def encode_host_snapshot(step: int, tick: int, cells: Cells, bodies: Bodies, empty_mask: np.ndarray) -> dict:
    """Encode one world snapshot from host arrays as a JSON-safe dict.

    Binary fields are transposed to `[z, y, x]` (3D) or `[z, x]` (2D)
    C-contiguous order and base64 encoded. Each overlay entry holds
    its `lo` and `hi` quantization bounds and the field `shape`.
    """
    material = as_numpy(cells.material, dtype=np.uint8)
    burn = as_numpy(cells.burn)
    burning = _b64(np.packbits(burn.transpose(2, 1, 0), bitorder="little")) if burn.any() else None
    top_material, top_y = top_view(material, empty_mask)
    overlays: dict[str, dict] = {}
    for name in OVERLAY_NAMES:
        values = as_numpy(getattr(cells, name), dtype=np.float32)
        lo, hi = _overlay_bounds(name, values)
        quantized, _, _ = quantize_field(values, lo, hi)
        overlays[name] = {
            "lo": lo,
            "hi": hi,
            "shape": [int(size) for size in quantized.shape],
            "data": _b64(np.transpose(quantized, (2, 1, 0))),
        }
    return {
        "step": int(step),
        "tick": int(tick),
        "shape": [int(size) for size in material.shape],
        "material": _b64(np.transpose(material, (2, 1, 0))),
        **({"burning": burning} if burning else {}),
        "top_material": _b64(np.transpose(top_material, (1, 0))),
        "top_y": _b64(np.transpose(top_y, (1, 0))),
        "overlays": overlays,
        "agents": encode_agents(bodies),
        "foraging": None,
    }


def encode_snapshot(state: WorldState, chem: Chemistry) -> dict:
    """Encode a `WorldState` by moving its arrays to the host first."""
    return encode_host_snapshot(int(state.step), int(state.tick), state.cells, state.bodies, as_numpy(chem.empty))


def _finite_or_none(value: float | None) -> float | None:
    """Return `value` as a float, or None when it is missing or non-finite."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def metrics_row(step: int, tick: int, metrics: dict | None) -> dict:
    """Return one strict-JSON metrics row for a step and tick.

    NaN and infinite metric values become None. A missing metrics dict
    reports zero alive bodies and no means.
    """
    if metrics is None:
        return {"step": int(step), "tick": int(tick), "alive_count": 0, "energy_mean": None, "health_mean": None}
    return {
        "step": int(step),
        "tick": int(tick),
        "alive_count": int(metrics.get("alive_count", 0)),
        "energy_mean": _finite_or_none(metrics.get("energy_mean")),
        "health_mean": _finite_or_none(metrics.get("health_mean")),
    }
