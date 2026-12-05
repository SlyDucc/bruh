"""Turns host-side JaxLife arrays into the JSON payloads the browser reads. NumPy only, no JAX."""

from __future__ import annotations

import base64
import math

import numpy as np

# TerrainState fields the page can draw, in menu order.
LAYERS = ("energy_amt", "max_energy", "energy_gain", "move_cost", "push_cost", "message_cost", "reproduce_cost")

# Order of Action.to_repr() in vendor/jaxlife/src/world/structs.py (AgentState.last_action).
ACTION_NAMES = (
    "x_move",
    "y_move",
    "push",
    "eat",
    "hit",
    "reproduce",
    "message_other",
    "terrain_energy_gain",
    "terrain_move_cost",
    "terrain_push_cost",
    "terrain_reproduce_cost",
)


def finite(x) -> float | None:
    """Returns x as a float, or None for NaN and infinity (JSON has no NaN)."""
    x = float(x)
    return x if math.isfinite(x) else None


def encode_layer(arr: np.ndarray) -> dict:
    """Quantizes a terrain layer indexed [x, y] to uint8, stored row-major as [y][x] and base64-encoded."""
    a = np.asarray(arr, dtype=np.float32).T
    ok = np.isfinite(a)
    lo = float(a[ok].min()) if ok.any() else 0.0
    hi = float(a[ok].max()) if ok.any() else 0.0
    if hi - lo > 1e-12:
        q = np.round((np.where(ok, a, lo) - lo) / (hi - lo) * 255.0)
    else:
        q = np.zeros_like(a)
    q = np.ascontiguousarray(q.astype(np.uint8))
    return {"lo": lo, "hi": hi, "w": a.shape[1], "h": a.shape[0], "data": base64.b64encode(q.tobytes()).decode()}


def _round(x: np.ndarray, digits: int = 2) -> list:
    return np.round(np.nan_to_num(np.asarray(x, dtype=np.float64)), digits).tolist()


def snapshot_payload(host: dict) -> dict:
    """Builds the /api/state payload from the arrays returned by the simulation's snapshot function."""
    alive = np.asarray(host["alive"], dtype=bool)
    bot_alive = np.asarray(host["bot_alive"], dtype=bool)
    return {
        "step": int(host["t"]),
        "agents": {
            "x": _round(host["agent_x"][alive]),
            "y": _round(host["agent_y"][alive]),
            "energy": _round(host["energy"][alive]),
            "age": _round(host["age"][alive], 0),
            "action": _round(host["last_action"][alive]),
            "type": np.asarray(host["brain_type"])[alive].astype(int).tolist(),
            "slot": np.flatnonzero(alive).tolist(),  # the index in the world state (slot 0 is the scout)
        },
        "bots": {
            "x": _round(host["bot_x"][bot_alive]),
            "y": _round(host["bot_y"][bot_alive]),
            "energy": _round(host["bot_energy"][bot_alive]),
        },
        "terrain": {name: encode_layer(host["terrain"][name]) for name in LAYERS},
    }


def metrics_row(step: int, metrics: dict) -> dict:
    """One history row: the chunk's mean of each metric, with NaN turned into None."""
    row = {"step": int(step)}
    for key, value in metrics.items():
        row[key] = finite(np.asarray(value))
    return row
