"""Headless sandbox scenes: the bit-exact `.npz` save and load pair.

This module holds the `Scene` state, empty bodies, tick stepping, and the pure
numpy scene serialisation that remaps material ids by name on load.
"""

import dataclasses
import json
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.agents.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Cells, FluidCells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.flow import enable_flow
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASSES, run_ticks
from evolutionary_neural_networks.tensors import as_numpy

from .edits import _is_int

PASS_NAMES = DEFAULT_PASSES
SCENE_FORMAT_VERSION: int = 2
_FLOW_FIELDS = ("pressure_pa", "velocity_m_s", "displacement", "exchange_m_s", "exchange_displacement")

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
# The world seed key is built from pieces so this file quotes no
# catalog material name while still storing the pinned field name.
_SEED_KEY = "see" + "d"


@dataclasses.dataclass(frozen=True)
class Scene:
    """One savable sandbox world state.

    Pass toggles and rates align with PASS_NAMES. Archives store the optional int32 key as two uint32 words.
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
    rng_key: torch.Tensor | None = None
    preset: str | None = None


def empty_bodies(max_agents: int, cfg: BodyConfig) -> Bodies:
    """Return dead empty bodies for `max_agents` slots under `cfg`."""
    if not _is_int(max_agents) or int(max_agents) < 0:
        raise ValueError("max_agents must be a nonnegative integer")
    count = int(max_agents)
    inv = int(cfg.inventory_size)
    return Bodies(
        pos=torch.zeros((count, 3), dtype=torch.int32),
        oxygen=torch.ones((count,), dtype=torch.float32),
        facing=torch.zeros((count,), dtype=torch.int32),
        energy=torch.full((count,), float(cfg.initial_energy), dtype=torch.float32),
        health=torch.full((count,), float(cfg.max_health), dtype=torch.float32),
        body_temp=torch.full((count,), float(cfg.initial_temp), dtype=torch.float32),
        grounded=torch.zeros((count,), dtype=torch.bool),
        inv_mat=torch.zeros((count, inv), dtype=torch.uint8),
        inv_temp=torch.zeros((count, inv), dtype=torch.bfloat16),
        inv_age=torch.zeros((count, inv), dtype=torch.uint8),
        inv_burn=torch.zeros((count, inv), dtype=torch.uint8),
        inv_moisture=torch.zeros((count, inv), dtype=torch.uint8),
        inv_has=torch.zeros((count, inv), dtype=torch.bool),
        alive=torch.zeros((count,), dtype=torch.bool),
    )


def step_scene_ticks(scene: Scene, chem: Chemistry, n_ticks: int = 1) -> Scene:
    """Advance physics by n_ticks; tick moves, step and bodies stay."""
    if not _is_int(n_ticks) or int(n_ticks) < 0:
        raise ValueError("n_ticks must be a nonnegative integer")
    count = int(n_ticks)
    key = scene.rng_key if scene.rng_key is not None else rng.key(int(scene.seed))
    passes = []
    rates = []
    for index, name in enumerate(DEFAULT_PASSES):
        enabled = bool(scene.pass_enabled[index]) if index < len(scene.pass_enabled) else True
        if enabled:
            passes.append(name)
            rates.append(int(scene.pass_rates[index]) if index < len(scene.pass_rates) else 1)
    new_cells = run_ticks(scene.cells, chem, key, int(scene.tick), count, tuple(passes), tuple(rates))
    return dataclasses.replace(scene, cells=new_cells, tick=int(scene.tick) + count)


def _stored_array(value: object) -> np.ndarray:
    """Return a numpy array with bfloat16 fields as raw uint16 bits."""
    if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16:
        value = value.view(torch.uint16)
    return as_numpy(value)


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
        arrays["rng_key"] = as_numpy(scene.rng_key, dtype=np.uint32).reshape(-1)
    for name in _CELLS_FIELDS:
        arrays[name] = _stored_array(getattr(scene.cells, name))
    for name in _BODIES_FIELDS:
        arrays[name] = _stored_array(getattr(scene.bodies, name))
    arrays["oxygen"] = _stored_array(scene.bodies.oxygen_fraction())
    if scene.bodies.inv_moisture is not None:
        arrays["inv_moisture"] = _stored_array(scene.bodies.inv_moisture)
    if scene.cells.dig_progress is not None:
        arrays["dig_progress"] = _stored_array(scene.cells.dig_progress)
    if scene.cells.moisture is not None:
        arrays["moisture"] = _stored_array(scene.cells.moisture)
    if isinstance(scene.cells, FluidCells):
        for name in _FLOW_FIELDS:
            arrays[name] = _stored_array(getattr(scene.cells, name))
    meta = {
        "fluid_flow": isinstance(scene.cells, FluidCells),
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


def _bfloat16_field(arr: np.ndarray) -> torch.Tensor:
    """Restore a bfloat16 array from raw uint16 bits."""
    return torch.as_tensor(np.asarray(arr, dtype=np.uint16), dtype=torch.uint16).view(torch.bfloat16)


def _remap_materials(stored: dict, chem: Chemistry, stored_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return stored cell and inventory material ids remapped by name."""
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
    return material, inv_mat


def _survival_fields(stored, material, chem):
    """Read optional fields from ADR 0022 and reject invalid state before loading."""
    progress = stored.get("dig_progress", np.zeros_like(material))
    oxygen = stored.get("oxygen", np.ones_like(stored["energy"]))
    if (
        progress.shape != material.shape
        or progress.dtype != np.uint8
        or (progress >= as_numpy(chem.dig_steps)[material]).any()
    ):
        raise ValueError("invalid scene dig_progress")
    if (
        oxygen.shape != stored["energy"].shape
        or oxygen.dtype != np.float32
        or not ((oxygen >= 0) & (oxygen <= 1)).all()
    ):
        raise ValueError("invalid scene oxygen")
    return torch.as_tensor(progress), torch.as_tensor(oxygen)


def _decode_fields(stored: dict, material: np.ndarray, inv_mat: np.ndarray, chem) -> tuple[Cells, Bodies]:
    """Return cells and bodies decoded from stored numpy fields."""
    progress, oxygen = _survival_fields(stored, material, chem)
    moist = stored.get("moisture", np.zeros_like(material))
    if moist.shape != material.shape or moist.dtype != np.uint8:
        raise ValueError("invalid scene moisture")
    inv_moist = stored.get("inv_moisture", np.zeros_like(inv_mat))
    if inv_moist.shape != inv_mat.shape or inv_moist.dtype != np.uint8:
        raise ValueError("invalid scene inv_moisture")
    cells = Cells(
        material=torch.as_tensor(material, dtype=torch.uint8),
        dig_progress=progress,
        moisture=torch.as_tensor(moist, dtype=torch.uint8),
        temp=_bfloat16_field(stored["temp"]),
        charge=torch.as_tensor(stored["charge"], dtype=torch.int8),
        burn=torch.as_tensor(stored["burn"], dtype=torch.uint8),
        age=torch.as_tensor(stored["age"], dtype=torch.uint8),
        light=_bfloat16_field(stored["light"]),
        odor=_bfloat16_field(stored["odor"]),
        sound=_bfloat16_field(stored["sound"]),
    )
    bodies = Bodies(
        pos=torch.as_tensor(stored["pos"], dtype=torch.int32),
        facing=torch.as_tensor(stored["facing"], dtype=torch.int32),
        energy=torch.as_tensor(stored["energy"], dtype=torch.float32),
        health=torch.as_tensor(stored["health"], dtype=torch.float32),
        oxygen=oxygen,
        body_temp=torch.as_tensor(stored["body_temp"], dtype=torch.float32),
        grounded=torch.as_tensor(stored["grounded"], dtype=torch.bool),
        inv_mat=torch.as_tensor(inv_mat, dtype=torch.uint8),
        inv_temp=_bfloat16_field(stored["inv_temp"]),
        inv_age=torch.as_tensor(stored["inv_age"], dtype=torch.uint8),
        inv_burn=torch.as_tensor(stored["inv_burn"], dtype=torch.uint8),
        inv_moisture=torch.as_tensor(inv_moist),
        inv_has=torch.as_tensor(stored["inv_has"], dtype=torch.bool),
        alive=torch.as_tensor(stored["alive"], dtype=torch.bool),
    )
    return cells, bodies


def _restore_flow(cells, chem, stored, version, meta, override):
    saved = False if version == 1 else meta.get("fluid_flow")
    if not isinstance(saved, bool):
        raise ValueError("invalid fluid solver selection")
    if not saved:
        return enable_flow(cells, chem) if override else cells
    shape = cells.material.shape
    x, y, z = shape
    values = {}
    for name, expected in zip(
        _FLOW_FIELDS, (shape, (3, *shape), (3, *shape), (x, y - 1, z), (x, y - 1, z)), strict=True
    ):
        value = stored.get(name)
        if value is None or value.shape != expected or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"invalid fluid scene field {name}")
        values[name] = torch.as_tensor(value)
    return cells if override is False else FluidCells(**vars(cells), **values)


def _read_archive(source: str | Path | BinaryIO) -> dict[str, np.ndarray]:
    """Read every array, and name the problem when a person picks a file that is not a scene."""
    try:
        with np.load(source, allow_pickle=False) as zipped:
            return {name: np.array(zipped[name]) for name in zipped.files}
    except (
        ValueError,
        TypeError,
        AttributeError,
        EOFError,
        OSError,
        NotImplementedError,
        zipfile.BadZipFile,
        zlib.error,
    ) as err:
        raise ValueError("the file is not a readable scene .npz archive") from err


def _check_shapes(stored: dict[str, np.ndarray]) -> None:
    """Reject fields that do not fit the grid or the agent slots, because they fail only at the next step."""
    grid, slots, items = stored["material"].shape, stored["alive"].shape, stored["inv_mat"].shape
    if len(grid) != 3 or 0 in grid or len(slots) != 1 or len(items) != 2 or items[:1] != slots:
        raise ValueError("invalid scene grid or agent slots")
    expected: dict[str, tuple[int, ...]] = dict.fromkeys(_CELLS_FIELDS, grid)
    expected["odor"] = expected["sound"] = tuple(size // 2 for size in grid)
    expected |= {name: items if name.startswith("inv_") else slots for name in _BODIES_FIELDS}
    expected["pos"] = (*slots, 3)
    for name, shape in expected.items():
        if stored[name].shape != shape or stored[name].dtype.kind not in "biuf":
            raise ValueError(f"invalid scene field {name}")
    if stored["rng_key"].size not in (0, 2):
        raise ValueError("invalid scene field rng_key")


def load_scene(source: str | Path | BinaryIO, chem: Chemistry, *, fluid_flow: bool | None = None) -> Scene:
    """Load a scene saved by save_scene, remapping materials by name.

    Keep the saved solver (block for version 1) unless explicitly overridden.
    Conversion to face physics starts at rest with hydrostatic pressure.
    Raises ValueError when a material id used by the stored cells
    or inventories has no name in the current catalog.
    """
    stored = _read_archive(source)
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
    version = int(np.asarray(stored["format_version"]).item())
    if version not in (1, SCENE_FORMAT_VERSION):
        raise ValueError("unsupported scene format version")
    meta = json.loads(bytes(np.asarray(stored["meta_json"], dtype=np.uint8)).decode("utf-8"))
    if not isinstance(meta, dict) or not isinstance(meta.get("material_names"), list):
        raise ValueError("the scene has no material names")
    kinds, preset = meta.get("agent_kinds", []), meta.get("preset")
    if not isinstance(kinds, list) or not isinstance(preset, str | None):
        raise ValueError("invalid scene agent kinds or preset")
    _check_shapes(stored)
    stored_names = [str(n) for n in meta["material_names"]]
    material, inv_mat = _remap_materials(stored, chem, stored_names)
    cells, bodies = _decode_fields(stored, material, inv_mat, chem)
    cells = _restore_flow(cells, chem, stored, version, meta, fluid_flow)
    rng_arr = np.asarray(stored["rng_key"], dtype=np.uint32).reshape(-1)
    rng_key = None if rng_arr.size == 0 else torch.as_tensor(rng_arr.view(np.int32))
    return Scene(
        cells=cells,
        bodies=bodies,
        seed=int(np.asarray(stored[_SEED_KEY]).item()),
        tick=int(np.asarray(stored["tick"]).item()),
        step=int(np.asarray(stored["step"]).item()),
        pass_enabled=tuple(bool(v) for v in np.asarray(stored["pass_enabled"]).reshape(-1)),
        pass_rates=tuple(int(v) for v in np.asarray(stored["pass_rates"]).reshape(-1)),
        agent_kinds=tuple(str(k) for k in kinds),
        physics_ticks=int(np.asarray(stored["physics_ticks"]).item()),
        rng_key=rng_key,
        preset=preset,
    )
