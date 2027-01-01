"""Write foraging replay archives and decode their food settings, including legacy defaults."""

from pathlib import Path
from typing import Any

import numpy as np

from evolutionary_neural_networks.scenarios.environments import DEFAULT_ENVIRONMENT, EnvironmentMix
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY

RECORDING = "foraging-replay.npz"
FOOD_DENSITY = "extra_food_density"
FOOD_INTERVAL = "food_interval"
PLANT_ENERGY_KEY = "plant_energy"
FRUIT_DECAY = "fruit_decays_to_seed"
SIGNAL_CHANNELS = "signal_channels"
INVENTORY_SIZE = "inventory_size"
HABITAT = "habitat"
SPAWN = "spawn"
LAYOUT_SHA256 = "layout_sha256"
GRID = "grid"
SEASON_STEPS = "season_steps"
SUBSOIL_SATURATION = "subsoil_saturation"
SUBSOIL_WIDTH = "subsoil_width"
METADATA_KEYS = frozenset(
    (
        FOOD_DENSITY,
        FOOD_INTERVAL,
        PLANT_ENERGY_KEY,
        FRUIT_DECAY,
        SIGNAL_CHANNELS,
        INVENTORY_SIZE,
        HABITAT,
        SPAWN,
        LAYOUT_SHA256,
        GRID,
        SEASON_STEPS,
        SUBSOIL_SATURATION,
        SUBSOIL_WIDTH,
    )
)


def validate_inventory(size, agents):
    """Keep Sim's per-world inventory indices within the signed integer range."""
    if type(size) is not int or not 1 <= size <= np.iinfo(np.int32).max // agents:
        raise ValueError("Expected a positive inventory_size that fits all agents in a world")


def write_recording(directory: Path, actions, *, density: float, interval: int):
    arrays: dict[str, Any] = {**actions, PLANT_ENERGY_KEY: PLANT_ENERGY, FOOD_DENSITY: density, FRUIT_DECAY: True}
    if interval:
        arrays[FOOD_INTERVAL] = interval
    temp = directory / "recording.tmp.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(directory / RECORDING)


def _subsoil(archive):
    if SUBSOIL_SATURATION not in archive.files and SUBSOIL_WIDTH not in archive.files:
        return None, None
    water = np.asarray(archive.get(SUBSOIL_SATURATION))
    if water.ndim or water.dtype.kind not in "iuf" or not 0 <= water.item() <= 1:
        raise ValueError("Expected subsoil saturation in [0, 1]")
    if SUBSOIL_WIDTH not in archive.files:
        return water.item(), None
    width = np.asarray(archive[SUBSOIL_WIDTH])
    if width.ndim or width.dtype.kind not in "iu" or width.item() < 1:
        raise ValueError("Expected a positive integer subsoil width")
    return water.item(), width.item()


def recorded_food(archive, habitat=DEFAULT_ENVIRONMENT):
    decay = np.asarray(archive.get(FRUIT_DECAY, False))
    if decay.ndim or decay.dtype.kind != "b":
        raise ValueError("Expected a boolean fruit_decays_to_seed scalar")
    density = np.asarray(archive.get(FOOD_DENSITY, 0.0))
    if density.ndim or density.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric extra_food_density scalar")
    water, width = _subsoil(archive)
    worlds = EnvironmentMix.from_options(
        habitat, extra_food_density=density.item(), subsoil_saturation=water, subsoil_width=width
    )
    interval = None
    if FOOD_INTERVAL in archive.files:
        value = np.asarray(archive[FOOD_INTERVAL])
        if value.ndim or value.dtype.kind not in "iu" or value.item() <= 0:
            raise ValueError("Expected a positive integer food_interval")
        interval = value.item()
    plant = None if interval is None else PLANT_ENERGY
    if PLANT_ENERGY_KEY in archive.files:
        value = np.asarray(archive[PLANT_ENERGY_KEY])
        if value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value):
            raise ValueError("Expected a finite numeric plant_energy scalar")
        plant = value.item()
    return worlds, interval, plant, decay.item()
