"""Define fixed sandbox simulation options."""

import pathlib
from dataclasses import dataclass

from evolutionary_neural_networks.matter.chemistry import DEFAULT_CATALOG_DIR

DEFAULT_SHAPE = (32, 16, 32)
DEFAULT_PHYSICS_TICKS = 4
DEFAULT_STEPS_PER_TICK = 1
DEFAULT_MAX_TPS = 30.0
DEFAULT_CAPACITY_FLOOR = 8
MAX_PHYSICS_TICKS = 16


@dataclass(frozen=True)
class SandboxSimConfig:
    """Fixed facts of one sandbox viewer run: grid size, seed, and preset.

    `None` for `physics_ticks` or `fluid_flow` takes the value saved with the genome, or the default.
    """

    size_x: int = DEFAULT_SHAPE[0]
    size_y: int = DEFAULT_SHAPE[1]
    size_z: int = DEFAULT_SHAPE[2]
    num_agents: int = 0
    physics_ticks: int | None = None
    seed: int = 42
    steps_per_tick: int = DEFAULT_STEPS_PER_TICK
    max_tps: float = DEFAULT_MAX_TPS
    catalog_dir: pathlib.Path = DEFAULT_CATALOG_DIR
    genome_path: pathlib.Path | None = None
    preset: str | None = "empty"
    warmup: bool = False
    fluid_flow: bool | None = None
