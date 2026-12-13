"""Headless sandbox inspection: cell reports, vision masks, action decode.

Layer 7 module for brief 230 slice 1, as amended by mail 232. It
holds the cell inspector with its neighbor reaction listing, the
agent vision mask helper, and the action logits decoder.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ..agents import senses
from ..agents.actions import FWD
from ..agents.bodies import Bodies, BodyConfig
from ..cells import Cells
from ..chemistry import Chemistry
from .edits import _is_int

INTERACT_NAMES: tuple[str, ...] = ("none", "eat", "pick_up", "place", "dig", "push")

_NEIGHBOR_DIRS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def _req_ok(req: int, is_true: bool) -> bool:
    """Return where a -1, 0, or 1 requirement holds (react pass rule)."""
    return req == -1 or (req == 0 and not is_true) or (req == 1 and is_true)


def _neighbor_reactions(
    chem: Chemistry,
    shape: tuple[int, int, int],
    cx: int,
    cy: int,
    cz: int,
    mat_id: int,
    material: np.ndarray,
    temp: np.ndarray,
    charge: np.ndarray,
    burn: np.ndarray,
) -> list[dict]:
    """List every nonzero-chance reaction slot over the face neighbors."""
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
    return reactions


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
    reactions = _neighbor_reactions(chem, shape, cx, cy, cz, mat_id, material, temp, charge, burn)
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
