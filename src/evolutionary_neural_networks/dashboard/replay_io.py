"""Reads replay recordings and builds their JSON data payloads."""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import struct
import zipfile
import zlib
from array import array

from evolutionary_neural_networks.dashboard.files import read_json, write_json

MAX_DATA_ELEMENTS = 2_000_000

REPLAY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.npz$")

_DTYPES = {"<f4": "f", "<f8": "d", "<i8": "q", "<i4": "i", "<i2": "h", "<u4": "I", "<u2": "H", "|u1": "B", "|b1": "B"}


def _check_int(name: str, value, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}")
    return value


def _npy_header(data: bytes) -> tuple[str, tuple, bool, int]:
    """(dtype, shape, fortran order, data offset) of one .npy entry."""
    if len(data) < 10 or not data.startswith(b"\x93NUMPY"):
        raise ValueError("not a .npy array")
    major = data[6]
    if major == 1:
        hlen = struct.unpack_from("<H", data, 8)[0]
        offset = 10 + hlen
        header = data[10:offset]
    elif major in (2, 3):
        hlen = struct.unpack_from("<I", data, 8)[0]
        offset = 12 + hlen
        header = data[12:offset]
    else:
        raise ValueError(f"unsupported .npy version {major}")
    if offset > len(data):
        raise ValueError("truncated .npy header in replay file")
    try:
        meta = ast.literal_eval(header.decode("latin1").strip())
        return str(meta["descr"]), tuple(int(d) for d in meta["shape"]), bool(meta["fortran_order"]), offset
    except (KeyError, IndexError, TypeError, ValueError, SyntaxError) as e:
        raise ValueError(f"unreadable .npy header in replay file: {e}") from e


def _read_array(data: bytes) -> tuple[str, tuple, list]:
    """One .npy entry as (dtype, shape, flat values). Supports the numeric dtypes the recorder writes."""
    descr, shape, fortran, offset = _npy_header(data)
    raw = data[offset:]
    count = 1
    for d in shape:
        count *= d
    if descr.startswith("<U"):
        width = int(descr[2:])
        if len(raw) < count * width * 4:
            raise ValueError("truncated array in replay file")
        text = raw[: count * width * 4].decode("utf-32-le").rstrip("\x00")
        return descr, shape, [text]
    code = _DTYPES.get(descr)
    if code is None:
        raise ValueError(f"unsupported array dtype {descr!r} in replay file")
    values = array(code)
    if len(raw) < count * values.itemsize:
        raise ValueError("truncated array in replay file")
    values.frombytes(raw[: count * values.itemsize])
    if struct.pack("@i", 1) != struct.pack("<i", 1) and descr.startswith("<"):
        values.byteswap()
    if fortran:
        raise ValueError("fortran-order arrays are not supported in replay files")
    return descr, shape, list(values)


def read_npz(path: pathlib.Path) -> dict[str, tuple[str, tuple, list]]:
    """Reads a recorded replay .npz (a zip of .npy arrays) with the standard library only."""
    try:
        with zipfile.ZipFile(path) as zf:
            return {n.removesuffix(".npy"): _read_array(zf.read(n)) for n in zf.namelist() if n.endswith(".npy")}
    except ValueError:
        raise
    except (OSError, EOFError, RuntimeError, struct.error, zlib.error, zipfile.BadZipFile) as e:
        raise ValueError(f"cannot read replay file {path.name}: {e}") from e


def _nested(shape: tuple, flat: list, is_float: bool):
    """Reshapes flat values to nested lists (row-major), rounding floats to 4 decimal places."""
    if len(flat) < _count(shape):
        raise ValueError("truncated array in replay file")
    it = iter(flat)

    def build(dims):
        if not dims:
            try:
                v = next(it)
            except StopIteration as e:
                raise ValueError("truncated array in replay file") from e
            return round(float(v), 4) if is_float else v
        return [build(dims[1:]) for _ in range(dims[0])]

    return build(shape)


def _count(shape: tuple) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _npy_meta(z: zipfile.ZipFile) -> dict:
    """The JSON meta string saved by bench.replay.save_replay, read from the .npz zip without numpy."""
    raw = z.read("meta.npy")
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not an .npz recording")
    if raw[6] == 1:  # npy v1: 2-byte header length at offset 8; v2/v3: 4-byte length at offset 8
        hlen, hstart = int.from_bytes(raw[8:10], "little"), 10
    else:
        hlen, hstart = int.from_bytes(raw[8:12], "little"), 12
    header = ast.literal_eval(raw[hstart : hstart + hlen].decode("latin1").strip())
    descr = str(header["descr"])
    if not descr.startswith("<U"):
        raise ValueError("recording meta is not a JSON string array")
    count = int(descr[2:])
    text = raw[hstart + hlen :][: count * 4].decode("utf-32-le").rstrip("\x00")
    return json.loads(text)


def _record_meta(path: pathlib.Path) -> dict:
    """A parent recording's meta: a sidecar ``<name>.json`` when present, else the meta inside the .npz."""
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        data = read_json(sidecar, None)
        if isinstance(data, dict) and isinstance(data.get("meta"), dict):
            return data["meta"]
        if isinstance(data, dict):
            return data
    with zipfile.ZipFile(path) as z:
        return _npy_meta(z)


def _rank_from_name(name: str) -> int | None:
    """The rank in a ``<stem>-r<rank>-s<seed>.npz`` replay file name, or None when it has none."""
    m = re.search(r"-r(\d+)-s\d+", name or "")
    return int(m.group(1)) if m else None


def _resolve_rank(parent_meta=None, npz_meta=None, filename=None, spec_rank=None) -> int:
    """The genome rank of a parent recording: parent_meta first, then the child spec, then the .npz meta,
    then the ``-r<rank>-s<seed>`` file name; 0 when no source carries one."""
    for source in (parent_meta, spec_rank, npz_meta):
        value = source.get("rank") if isinstance(source, dict) else source
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return int(value)
    from_name = _rank_from_name(pathlib.Path(filename).name if filename else "")
    return from_name if from_name is not None else 0


def _shapes(arrays: dict) -> dict:
    return {k: [int(s) for s in getattr(v, "shape", [])] for k, v in arrays.items()}


def _config_subset(config: dict) -> dict:
    keys = ("MAP_SIZE", "CELL_SIZE", "FOOD_MAX_PER_CELL", "FOOD_AMOUNT", "WATER_BODIES")
    return {k: config[k] for k in keys if k in (config or {})}


def _meta_config(meta) -> dict | None:
    """The world config dict stored in a parent/branch meta, when present (no JAX/numpy needed)."""
    config = meta.get("config") if isinstance(meta, dict) else None
    return config if isinstance(config, dict) and config else None


def _edit_config(config: dict | None) -> dict | None:
    """Config for validate_edit at the API layer, or None to leave gating to the child.

    A stored meta config may be a subset (bench.replay saves only _CONFIG_KEYS, which lacks the
    gating keys FOOD_CUES/FOOD_PATCHES/PREDATORS). Passing such a subset verbatim would make
    validate_edit reject poison/patch/predator edits for a *missing* key, so a gating key that
    is absent here stays permissive (the child enforces it with the full arena config) while a
    key present with a falsy/0 value still gates at the API layer. MAP_SIZE, when present, is
    enforced either way. With no config at all this returns None and the child enforces all.
    """
    if not isinstance(config, dict) or not config:
        return None
    effective = dict(config)
    effective.setdefault("FOOD_CUES", True)
    effective.setdefault("FOOD_PATCHES", 1)
    effective.setdefault("PREDATORS", 1)
    return effective


def _saved_map_sidecar(run_dir: pathlib.Path, name: str) -> dict:
    data = read_json(run_dir / "maps" / f"{name}.json", None)
    return data if isinstance(data, dict) else {}


def _terrain_arrays(terrain: dict) -> dict:
    """A saved map's arrays (food, poison, water, patch_centers), shape-checked, as numpy."""
    import numpy as np

    try:
        food = np.asarray(terrain["food"], np.float32)
        poison = np.asarray(terrain["poison"], np.float32)
        water = np.asarray(terrain["water"]).astype(bool)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"a saved map needs food, poison and water arrays: {e}") from e
    if poison.shape != food.shape or water.shape != food.shape or food.ndim != 2:
        raise ValueError(
            f"saved map food/poison/water must be equal 2-D shapes, not {food.shape}, {poison.shape}, {water.shape}"
        )
    centers = np.asarray(terrain.get("patch_centers") or [], np.int64).reshape(-1, 2)
    return {"food": food, "poison": poison, "water": water, "patch_centers": centers}


def _load_map_terrain(path: pathlib.Path) -> dict:
    """A saved map file (``runs/<run>/maps/<name>.npz``) as a terrain dict for bench.replay."""
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        return {
            "food": np.array(z["food"]),
            "poison": np.array(z["poison"]),
            "water": np.array(z["water"]),
            "patch_centers": np.array(z["patch_centers"]).tolist() if "patch_centers" in z.files else [],
        }


def _write_map(out: pathlib.Path, terrain: dict, meta: dict) -> str:
    """Writes ``<out>.npz`` (terrain arrays) and ``<out>.json`` (meta plus a terrain hash); returns the hash."""
    import numpy as np

    arrays = _terrain_arrays(terrain)
    digest = hashlib.sha256()
    for k in sorted(arrays):
        digest.update(k.encode())
        digest.update(np.ascontiguousarray(arrays[k]).tobytes())
    out.parent.mkdir(parents=True, exist_ok=True)
    npz_path = out.with_suffix(".npz")
    tmp = npz_path.with_name(npz_path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(npz_path)
    write_json(out.with_suffix(".json"), {**meta, "hash": digest.hexdigest()})
    return digest.hexdigest()


def _replay_info(arrays: dict, name: str):
    """The recording's info dict plus steps, agents, map size, and sent-message shape."""
    try:
        info = json.loads(str(arrays["info"][2][0]))
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(f"replay file {name} has no readable metadata") from e
    try:
        sent_shape = arrays["sent_msgs"][1]
        steps = int(info["steps"])
        agents = int(info["agents"])
        map_size = [int(info["map"][0]), int(info["map"][1])]
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise ValueError(f"replay file {name} has unreadable metadata") from e
    return info, steps, agents, map_size, sent_shape


def _replay_out_arrays(arrays: dict, name: str):
    """The JSON-ready arrays of a recording, plus whether brain activity is included."""

    def nested(key):
        descr, shape, flat = arrays[key]
        return _nested(shape, flat, descr.startswith("<f"))

    for key in (
        "positions",
        "energy",
        "alive",
        "last_action",
        "sent_msgs",
        "heard_msgs",
        "food_per_cell",
        "predator_positions",
    ):
        if key not in arrays:
            raise ValueError(f"replay file {name} is missing the {key} array")
    try:
        out_arrays = {
            "positions": nested("positions"),
            "energy": nested("energy"),
            "alive": [[bool(v) for v in row] for row in nested("alive")],
            "actions": nested("last_action"),
            "sent": nested("sent_msgs"),
            "heard": nested("heard_msgs"),
            "food": nested("food_per_cell"),
            "predators": nested("predator_positions"),
        }
    except KeyError as e:
        raise ValueError(f"replay file {name} is missing an array") from e
    if "food_eaten" in arrays:
        out_arrays["food_eaten"] = nested("food_eaten")
    if "age" in arrays:
        out_arrays["age"] = nested("age")
    act_key = "node_activity" if "node_activity" in arrays else "brain_activity" if "brain_activity" in arrays else None
    activity_included = act_key is not None and _count(arrays[act_key][1]) <= MAX_DATA_ELEMENTS
    if activity_included:
        out_arrays["activity"] = nested(act_key)
    return out_arrays, activity_included


def _replay_rules(info: dict) -> dict:
    """The editable per-step rules: recorded values, else derived from the recorded arena config."""
    raw_rules = info.get("rules") if isinstance(info.get("rules"), dict) else {}
    rules = {
        k: v
        for k, v in raw_rules.items()
        if k in ("cue_polarity", "food_spawn_rate", "food_decay", "message_cost")
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
    }
    # Recordings made before info carried rules still record the arena config: derive
    # the current per-step values from it (bench.edits RULE_CHANGE_KEYS only; hear_range
    # is captured when the world is built, so it is never an editable rule).
    raw_config = info.get("config") if isinstance(info.get("config"), dict) else {}
    for config_key, rule_key in (
        ("FOOD_SPAWN_PER_STEP", "food_spawn_rate"),
        ("FOOD_DECAY", "food_decay"),
        ("MESSAGE_COST", "message_cost"),
    ):
        value = raw_config.get(config_key)
        if rule_key not in rules and isinstance(value, (int, float)) and not isinstance(value, bool):
            rules[rule_key] = int(value) if rule_key == "food_spawn_rate" else float(value)
    return rules


def _replay_meta(
    info: dict, arrays: dict, activity_included: bool, steps: int, agents: int, map_size, sent_shape
) -> dict:
    """The meta object of a recording's JSON data payload."""

    def opt_int(key):
        v = info.get(key)
        return int(v) if isinstance(v, int) and not isinstance(v, bool) else None

    def opt_float(key):
        v = info.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    raw_flags = info.get("flags") if isinstance(info.get("flags"), dict) else {}
    flags = {
        "FOOD_CUES": bool(raw_flags.get("FOOD_CUES", False)),
        "FOOD_PATCHES": bool(raw_flags.get("FOOD_PATCHES", False)),
        "PREDATORS": bool(raw_flags.get("PREDATORS", False)),
    }
    raw_centers = info.get("patch_centers") if isinstance(info.get("patch_centers"), list) else []
    patch_centers = [
        [int(c[0]), int(c[1])]
        for c in raw_centers
        if isinstance(c, (list, tuple)) and len(c) >= 2 and all(isinstance(v, (int, float)) for v in c[:2])
    ]
    raw_agents = info.get("activity_agents")
    activity_agents = [int(a) for a in raw_agents] if isinstance(raw_agents, list) else []
    brain = info.get("brain_graph")
    if "node_activity" not in arrays or not (isinstance(brain, dict) and isinstance(brain.get("nodes"), list)):
        brain = None
    return {
        "steps": steps,
        "agents": agents,
        "map": map_size,
        "channels": int(sent_shape[-1]) if len(sent_shape) == 3 else 0,
        "hear_range": opt_float("hear_range"),
        "vision_range": opt_int("vision_range"),
        "scout_vision_range": opt_int("scout_vision_range"),
        "scout_agent": opt_int("scout_agent"),
        "selected_agent": opt_int("selected_agent") or 0,
        "activity_agents": activity_agents,
        "activity_included": activity_included,
        "flags": flags,
        "rules": _replay_rules(info),
        "patch_centers": patch_centers,
        "brain": brain,
    }


def replay_data_from_arrays(arrays: dict, name: str) -> dict:
    """The replay as JSON for the web view: {meta, arrays}, floats rounded to 4 decimal places."""
    info, steps, agents, map_size, sent_shape = _replay_info(arrays, name)
    out_arrays, activity_included = _replay_out_arrays(arrays, name)
    meta = _replay_meta(info, arrays, activity_included, steps, agents, map_size, sent_shape)
    return {"meta": meta, "arrays": out_arrays}
