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
HABITAT = "habitat"
SPAWN = "spawn"
LAYOUT_SHA256 = "layout_sha256"
GRID = "grid"
SEASON_STEPS = "season_steps"
METADATA_KEYS = frozenset(
    (
        FOOD_DENSITY,
        FOOD_INTERVAL,
        PLANT_ENERGY_KEY,
        FRUIT_DECAY,
        SIGNAL_CHANNELS,
        HABITAT,
        SPAWN,
        LAYOUT_SHA256,
        GRID,
        SEASON_STEPS,
    )
)


def write_recording(directory: Path, actions, *, density: float, interval: int):
    arrays: dict[str, Any] = {**actions, PLANT_ENERGY_KEY: PLANT_ENERGY, FOOD_DENSITY: density, FRUIT_DECAY: True}
    if interval:
        arrays[FOOD_INTERVAL] = interval
    temp = directory / "recording.tmp.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(directory / RECORDING)


def recorded_food(archive, habitat=DEFAULT_ENVIRONMENT):
    decay = np.asarray(archive.get(FRUIT_DECAY, False))
    if decay.ndim or decay.dtype.kind != "b":
        raise ValueError("Expected a boolean fruit_decays_to_seed scalar")
    density = np.asarray(archive.get(FOOD_DENSITY, 0.0))
    if density.ndim or density.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric extra_food_density scalar")
    worlds = EnvironmentMix.from_options(habitat, extra_food_density=density.item())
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
