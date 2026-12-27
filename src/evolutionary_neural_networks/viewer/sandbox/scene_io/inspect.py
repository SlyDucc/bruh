"""Headless sandbox inspection: cell reports, vision masks, action decode.

This module holds the cell inspector with its neighbor reaction listing, the
agent vision mask helper, and the action logits decoder.
"""

import numpy as np
import torch

from evolutionary_neural_networks.sim_adapter.agents import los, senses
from evolutionary_neural_networks.sim_adapter.agents.actions import FWD
from evolutionary_neural_networks.sim_adapter.agents.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import as_numpy

from .edits import _is_int

INTERACT_NAMES: tuple[str, ...] = ("none", "eat", "pick_up", "place", "dig", "push")

_NEIGHBOR_DIRS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def _req_ok(req: int, is_true: bool) -> bool:
    """Return where a -1, 0, or 1 requirement holds (react pass rule)."""
    return req == -1 or (req == 0 and not is_true) or (req == 1 and is_true)


def _neighbor_reactions(
    chem: Chemistry,
    shape: tuple[int, ...],
    cx: int,
    cy: int,
    cz: int,
    mat_id: int,
    material: np.ndarray,
    temp: np.ndarray,
    charge: np.ndarray,
    burn: np.ndarray,
) -> list[dict]:
    chance_t = as_numpy(chem.chance, dtype=np.float32)
    prod_a = as_numpy(chem.prod_a)
    prod_b = as_numpy(chem.prod_b)
    temp_lo_t = as_numpy(chem.temp_lo, dtype=np.float32)
    temp_hi_t = as_numpy(chem.temp_hi, dtype=np.float32)
    charged_req = as_numpy(chem.charged_req)
    burning_req = as_numpy(chem.burning_req)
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
    material = as_numpy(cells.material)
    temp = as_numpy(cells.temp, dtype=np.float32)
    charge = as_numpy(cells.charge)
    burn = as_numpy(cells.burn)
    age = as_numpy(cells.age)
    light = as_numpy(cells.light, dtype=np.float32)
    odor = as_numpy(cells.odor, dtype=np.float32)
    sound = as_numpy(cells.sound, dtype=np.float32)
    mat_id = int(material[cx, cy, cz])
    reactions = _neighbor_reactions(chem, shape, cx, cy, cz, mat_id, material, temp, charge, burn)
    return {
        "x": cx,
        "y": cy,
        "z": cz,
        "material": mat_id,
        "material_name": chem.names[mat_id],
        "state": int(as_numpy(chem.state)[mat_id]),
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

    Uses the line-of-sight helper from `agents/los.py`. visible_cells and touch_cells are
    (9, 9, 9) bool patches in the facing frame; touch includes
    visible. scalar is exactly the sense_all scalar for the slot.
    aim_pos is one cell ahead along facing.
    """
    if not _is_int(slot) or not 0 <= int(slot) < int(bodies.pos.shape[0]):
        raise ValueError("agent slot out of range")
    idx = int(slot)
    pos_arr = as_numpy(bodies.pos)
    pos = (int(pos_arr[idx, 0]), int(pos_arr[idx, 1]), int(pos_arr[idx, 2]))
    facing = int(as_numpy(bodies.facing)[idx])
    alive = bool(as_numpy(bodies.alive)[idx])
    fwd = as_numpy(FWD, dtype=np.int64)[facing]
    aim_pos = (pos[0] + int(fwd[0]), pos[1], pos[2] + int(fwd[1]))
    # The eye sits two cells behind the patch center in the facing frame.
    center = (pos[0] + 2 * int(fwd[0]), pos[1], pos[2] + 2 * int(fwd[1]))
    halo = los.PATCH_SIZE // 2 + 2
    padded = torch.nn.functional.pad(cells.material, (halo,) * 6)
    region = tuple(slice(c + 2, c + 2 + los.PATCH_SIZE) for c in center)
    patch = torch.rot90(padded[region], -facing, (0, 2))
    see_flat = (chem.transparency[patch.long()] > senses.OPAQUE_THRESHOLD).flatten()
    see_flat[los.EYE_FLAT] = True
    vis = as_numpy(los.los_visible(see_flat))
    touch = vis | as_numpy(los.TOUCH_MASK)
    _, scalar_all, _ = senses.sense_all(cells, bodies, chem, cfg)
    return {
        "slot": idx,
        "alive": alive,
        "pos": pos,
        "facing": facing,
        "aim_pos": aim_pos,
        "visible_cells": vis,
        "touch_cells": touch,
        "scalar": as_numpy(scalar_all[idx], dtype=np.float32),
    }


def decode_action_logits(logits: np.ndarray | torch.Tensor) -> dict:
    """Decode 13 action logits into named fields and an interact name.

    Order follows the actions module: turn, move_forward,
    move_side, jump_climb, aim_pitch, aim_yaw, signal, then the
    interact argmax over logits 7..12 with ties to the lowest index.
    """
    arr = as_numpy(logits, dtype=np.float32).reshape(-1)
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
