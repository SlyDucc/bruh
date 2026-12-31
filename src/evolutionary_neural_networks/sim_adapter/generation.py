"""Generate Sim worlds in host tensors and return the cell fields on the catalog device."""

import ctypes as ct
import math
import operator
import struct
from functools import cache
from typing import NamedTuple

import numpy as np
import torch

from evolutionary_neural_networks._native import function
from evolutionary_neural_networks.sim_adapter._buffers import Buffers, _Buffers, _Field
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import as_numpy, tree_map


class GeneratedWorld(NamedTuple):
    cells: Cells
    spawn: np.ndarray
    metadata: dict


class _Regions(ct.Structure):
    _fields_ = [("side", ct.c_int), ("names", ct.POINTER(ct.c_char_p))]


class _Options(ct.Structure):
    _fields_ = [
        ("preset", ct.c_char_p),
        ("regions", _Regions),
        ("density", ct.c_double),
        ("agents", ct.c_int),
        *((name, ct.POINTER(ct.c_int)) for name in ("per_cue", "side", "food_side", "n_bricks")),
        ("breach_width", ct.c_int),
        ("ledge_height", ct.c_int),
    ]


_Emit = ct.CFUNCTYPE(ct.c_bool, ct.c_char_p, ct.c_char_p, ct.c_void_p, ct.c_size_t)


def _call(name, *args):
    call = function("bruh_" + name, ct.c_char_p, *map(type, args))
    if error := call(*args):
        raise ValueError(error.decode())


def _collect(name, *args):
    """Copy each field before the native call releases its temporary layout."""
    records = []

    @_Emit
    def emit(key, kind, data, size):
        try:
            raw = bytearray((ct.c_ubyte * size).from_address(data)) if size else bytearray()
            records.append((key.decode(), kind, raw))
            return True
        except BaseException:
            return False

    _call(name, *args, emit)
    return records


@cache
def biome_names() -> tuple[str, ...]:
    return tuple(raw.decode() for _, _, raw in _collect("biome_names"))


@cache
def environment_names() -> tuple[str, ...]:
    return tuple(raw.decode() for _, _, raw in _collect("environment_names"))


@cache
def world_presets() -> tuple[str, ...]:
    return tuple(raw.decode() for _, _, raw in _collect("world_presets"))


@cache
def default_environment() -> str:
    return _collect("default_environment")[0][2].decode()


@cache
def default_region_side() -> int:
    return function("bruh_default_region_side", ct.c_int)()


def _integer(value, name="value", low=-(2**31), high=2**31) -> int:
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not low <= number < high:
        raise ValueError(f"{name} is outside Sim's integer range")
    return number


def _seed(value):
    return ct.c_uint64(_integer(value, "seed", 0, 2**64))


def _name(value: str) -> bytes:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("expected a name without null bytes")
    return value.encode()


def _regions(side, biomes):
    if biomes is not None and not biomes:
        raise ValueError("unknown or empty region biomes")
    names = tuple(map(_name, biomes or ()))
    side = default_region_side() if side is None else _integer(side, "region side")
    return _Regions(side, (ct.c_char_p * (len(names) + 1))(*names))


def region_bounds(size: int, side: int) -> list[tuple[int, int]]:
    records = _collect("region_bounds", ct.c_int(_integer(size, "size")), ct.c_int(_integer(side, "region side")))
    return [struct.unpack("=ii", raw) for _, _, raw in records]


def patchwork_plan(
    grid: Config, seed: int, biomes: tuple[str, ...] | None = None, side: int | None = None
) -> list[tuple[tuple[int, int], tuple[int, int], str, int]]:
    axes = [ct.c_int(_integer(n, "grid dimension")) for n in grid.shape]
    regions = []
    for biome, _, raw in _collect("patchwork_plan", *axes, _seed(seed), _regions(side, biomes)):
        x0, x1, z0, z1, local_seed = struct.unpack("=5q", raw)
        regions.append(((x0, x1), (z0, z1), biome, local_seed))
    return regions


def _host_buffers(shape, chem: Chemistry) -> Buffers:
    shape = tuple(_integer(n, "grid dimension") for n in shape)
    if len(shape) != 3 or math.prod(shape) >= 2**31:
        raise ValueError(f"expected a 3D grid with int32 indices, got {shape}")
    # Refresh the cached contiguous views after edits to strided tables. See test_generation.py.
    host = chem.replace() if chem.state.device.type == "cpu" else chem.cpu()
    return Buffers(shape, host)


def _fields(buf):
    fields = (_Field * len(buf.storage))(*((None, 0) if x is None else (x.data_ptr(), x.nbytes) for x in buf.storage))
    return ct.pointer(buf.settings), _Buffers(fields, len(fields))


def _material(value, chem, shape=None):
    ids = as_numpy(value)
    if ids.ndim != 3 or (shape is not None and ids.shape != shape):
        raise ValueError(f"expected material shape {shape or '(x, y, z)'}, got {ids.shape}")
    if ids.dtype.kind not in "iu" or (ids.size and (ids.min() < 0 or ids.max() >= len(chem.names))):
        raise ValueError("expected integer material IDs from the Sim catalog")
    return torch.from_numpy(np.array(ids, dtype=np.uint8, order="C", copy=True))


def _positions(raw):
    return np.frombuffer(raw, dtype=np.int32).reshape(-1, 3)


def _metadata(kind, raw, grid):
    if kind == b"scalar":
        return struct.unpack("=i", raw)[0]
    if kind == b"mask":
        return np.frombuffer(raw, dtype=bool).reshape(grid.size_x, grid.size_z)
    if kind == b"positions":
        return _positions(raw)
    if kind == b"integers":
        return np.frombuffer(raw, dtype=np.int32)
    raise ValueError(f"unknown layout field type {kind!r}")


def generate_world(
    grid: Config,
    chem: Chemistry,
    seed: int = 0,
    *,
    preset: str | None = None,
    region_side: int | None = None,
    region_biomes: tuple[str, ...] | None = None,
    extra_food_density: float = 0.0,
    subsoil_saturation: float | None = None,
    subsoil_width: int | None = None,
    agents: int = 1,
    per_cue: int | None = None,
    side: int | None = None,
    food_side: int | None = None,
    n_bricks: int | None = None,
    breach_width: int = 2,
    ledge_height: int = 2,
    material: torch.Tensor | np.ndarray | None = None,
) -> GeneratedWorld:
    """Initialize one world using Sim's preset or a custom grid of material IDs."""
    if material is not None:
        if preset not in (None, "blank"):
            raise ValueError("a complete material grid cannot use a preset layout")
        preset = "blank"
    options = _Options(
        None if preset is None else _name(preset),
        _regions(region_side, region_biomes),
        float(extra_food_density),
        _integer(agents, "agents"),
        *(None if n is None else ct.pointer(ct.c_int(_integer(n))) for n in (per_cue, side, food_side, n_bricks)),
        _integer(breach_width, "breach_width"),
        _integer(ledge_height, "ledge_height"),
    )
    buf = _host_buffers(grid.shape, chem)
    cells = buf.cells()
    ids = None if material is None else _material(material, chem, grid.shape)
    buf.optional("material", ids, grid.shape, torch.uint8)
    args = (*_fields(buf), _seed(seed), ct.pointer(options))
    if subsoil_saturation is None:
        if subsoil_width is not None:
            raise ValueError("Subsoil width requires a saturation")
        spawn, *fields = _collect("generate_world", *args)
    else:
        if not 0 <= subsoil_saturation <= 1:
            raise ValueError("Expected subsoil saturation in [0, 1]")
        width = ct.POINTER(ct.c_int)()
        if subsoil_width is not None:
            width = ct.pointer(ct.c_int(_integer(subsoil_width, "subsoil_width")))
        spawn, *fields = _collect("generate_world_with_subsoil", *args, ct.c_float(subsoil_saturation), width)
    metadata = {key: _metadata(kind, raw, grid) for key, kind, raw in fields}
    if chem.state.device.type != "cpu":
        cells = tree_map(lambda t: t.to(chem.state.device), cells)
    return GeneratedWorld(cells, _positions(spawn[2]), metadata)


def safe_spawn_spots(cells: Cells, chem: Chemistry) -> np.ndarray:
    ids = _material(cells.material, chem)
    buf = _host_buffers(ids.shape, chem)
    buf.add("material", ids, ids.shape, torch.uint8)
    return _positions(_collect("safe_spawn_spots", *_fields(buf))[0][2])


def _select_spawns(name: str, spots: np.ndarray, count: int, seed: int, *options) -> np.ndarray:
    spots = np.asarray(spots)
    if spots.ndim != 2 or spots.shape[1] != 3 or spots.dtype.kind not in "iu":
        raise ValueError("expected integer spawn spots of shape (n, 3)")
    if len(spots) >= 2**31:
        raise ValueError("too many spawn cells")
    if spots.size and (spots.min() < -(2**31) or spots.max() >= 2**31):
        raise ValueError("spawn coordinates must fit int32")
    data = np.ascontiguousarray(spots, dtype=np.int32)
    args = data.ctypes.data_as(ct.c_void_p), ct.c_size_t(len(data)), ct.c_int(_integer(count, "count"))
    return _positions(_collect(name, *args, *options, _seed(seed))[0][2])


def choose_spawns(spots: np.ndarray, count: int, *, cluster: bool = False, seed: int = 0) -> np.ndarray:
    """Spread bodies across the ordered positions or cluster them around a seeded anchor."""
    return _select_spawns("choose_spawns", spots, count, seed, ct.c_bool(cluster))


def sample_spawns(spots: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Sample distinct positions without replacement and return an int32 (count, 3) array in body order."""
    return _select_spawns("sample_spawns", spots, count, seed)


def scatter_food(
    material: torch.Tensor | np.ndarray, chem: Chemistry, seed: int, density: float, foods: tuple[str, ...]
) -> np.ndarray:
    ids = _material(material, chem)
    buf = _host_buffers(ids.shape, chem)
    buf.add("material", ids, ids.shape, torch.uint8)
    names = bytes(chem.names.index(name) for name in foods)
    _call(
        "scatter_food",
        *_fields(buf),
        _seed(seed),
        ct.c_double(float(density)),
        ct.c_char_p(names),
        ct.c_size_t(len(names)),
    )
    return material if density == 0 and isinstance(material, np.ndarray) else ids.numpy()
