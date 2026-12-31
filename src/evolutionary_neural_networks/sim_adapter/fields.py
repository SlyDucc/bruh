"""Define the body and grid records shared by the Sim adapter and its clients."""

import ctypes as ct
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType

import numpy as np
import torch
from torch import Tensor

from evolutionary_neural_networks._native import function
from evolutionary_neural_networks.tensors import TensorRecord, tensor_record


@tensor_record
class Cells(TensorRecord):
    """Current material fields, optionally prefixed with one or more world dimensions."""

    material: Tensor
    temp: Tensor
    charge: Tensor
    burn: Tensor
    age: Tensor
    light: Tensor
    odor: Tensor
    sound: Tensor
    dig_progress: Tensor | None = field(kw_only=True, default=None)
    moisture: Tensor | None = field(kw_only=True, default=None)

    def clear_changed_sites(self, previous: Tensor):
        """Keep excavation work only at sites left intact by a viewer or scenario edit."""
        if self.dig_progress is None:
            return self
        return self.replace(dig_progress=self.dig_progress.masked_fill(self.material != previous, 0))


@tensor_record
class FluidCells(Cells):
    """Include the face and pressure fields of a Sim flow world."""

    pressure_pa: Tensor
    velocity_m_s: Tensor
    displacement: Tensor
    exchange_m_s: Tensor
    exchange_displacement: Tensor


class _BodyOption(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("value", ct.c_double)]


def _body_defaults() -> dict[str, float]:
    options = function("body_defaults", ct.POINTER(_BodyOption))()
    defaults = {}
    for option in options:
        if not option.name:
            break
        value = option.value
        # Keep the shortest float32 decimal in saved configs, e.g. 0.1 for eat_cost.
        defaults[option.name.decode()] = value if value.is_integer() else float(str(np.float32(value)))
    return defaults


BODY_DEFAULTS = MappingProxyType(_body_defaults())


@dataclass(frozen=True)
class BodyConfig:
    """Frozen body constants for one material world."""

    inventory_size: int = int(BODY_DEFAULTS["inventory_size"])
    allow_place: bool = bool(BODY_DEFAULTS["allow_place"])
    initial_energy: float = BODY_DEFAULTS["initial_energy"]
    max_energy: float = BODY_DEFAULTS["max_energy"]
    max_health: float = BODY_DEFAULTS["max_health"]
    initial_temp: float = BODY_DEFAULTS["initial_temp"]
    life_cost: float = BODY_DEFAULTS["life_cost"]
    move_cost: float = BODY_DEFAULTS["move_cost"]
    turn_cost: float = BODY_DEFAULTS["turn_cost"]
    eat_cost: float = BODY_DEFAULTS["eat_cost"]
    action_cost: float = BODY_DEFAULTS["action_cost"]
    signal_cost: float = BODY_DEFAULTS["signal_cost"]
    dig_strength: float = BODY_DEFAULTS["dig_strength"]
    eat_max_hardness: float = BODY_DEFAULTS["eat_max_hardness"]
    push_strength: float = BODY_DEFAULTS["push_strength"]
    signal_amp: float = BODY_DEFAULTS["signal_amp"]
    passive_move_sound: float = BODY_DEFAULTS["passive_move_sound"]
    passive_dig_sound: float = BODY_DEFAULTS["passive_dig_sound"]
    temp_comfort_lo: float = BODY_DEFAULTS["temp_comfort_lo"]
    temp_comfort_hi: float = BODY_DEFAULTS["temp_comfort_hi"]
    temp_harm_rate: float = BODY_DEFAULTS["temp_harm_rate"]
    fire_damage: float = BODY_DEFAULTS["fire_damage"]
    crush_damage: float = BODY_DEFAULTS["crush_damage"]
    starve_damage: float = BODY_DEFAULTS["starve_damage"]
    oxygen_use: float = BODY_DEFAULTS["oxygen_use"]
    oxygen_recovery: float = BODY_DEFAULTS["oxygen_recovery"]
    drown_damage: float = BODY_DEFAULTS["drown_damage"]
    heal_rate: float = BODY_DEFAULTS["heal_rate"]
    health_m_weight: float = 1.0
    signal_channels: int = int(BODY_DEFAULTS["signal_channels"])
    allow_signal: bool = bool(BODY_DEFAULTS["allow_signal"])
    allow_hear: bool = True
    hearing_radius: float = 12.0
    parallel_actions: bool = bool(BODY_DEFAULTS["parallel_actions"])
    vision_rays: bool = False
    vision_range: int = 24


HEAT_FIELDS = ("lee", "end_lee", "local_temp", "generated", "loss", "shiver_cost", "wind_speed")


class Airflow(IntEnum):
    """Select the same wind and ventilation rules as Sim's Airflow enum."""

    SINGLE_RAY = 1
    BYPASS = 2
    VENTILATED = 3


@dataclass(frozen=True)
class HeatExchange:
    """Sim writes readings in place, in HEAT_FIELDS order, for each world and agent."""

    outdoor: Tensor
    direction: Tensor
    readings: Tensor
    reach: int = 7
    wind_speed: float = 9.0
    insulation: float = 0.25
    heat_per_energy: float = 1.0
    max_shiver: float = 0.25
    airflow: Airflow = Airflow.VENTILATED
    loss_response: bool = False
    simultaneous: bool = False
    max_active: float = 0.0
    effort: Tensor | None = None
    active_cost: Tensor | None = None
    solar: Tensor | None = None
    solar_gain: Tensor | None = None


POSE_WIDTH = 14
MOTION_MODEL = "capsule-v1"
BODY_RADIUS = 0.35
BODY_HEIGHT = 0.9


@tensor_record
class Bodies(TensorRecord):
    """Body state for one or more worlds.

    Positions have shape `(..., A, 3)` in (x, y, z) order. Facing values 0 through 3 point along +x, +z, -x, -z.
    Inventory slots have shape `(..., A, C)`. Bodies built without optional fields are silent, carry dry items
    and start with a full oxygen supply.
    """

    pos: torch.Tensor
    facing: torch.Tensor
    energy: torch.Tensor
    health: torch.Tensor
    body_temp: torch.Tensor
    grounded: torch.Tensor
    inv_mat: torch.Tensor
    inv_temp: torch.Tensor
    inv_age: torch.Tensor
    inv_burn: torch.Tensor
    inv_has: torch.Tensor
    alive: torch.Tensor
    signal: torch.Tensor | None = None
    oxygen: torch.Tensor | None = None
    inv_moisture: torch.Tensor | None = None
    pose: torch.Tensor | None = None

    def continuous(self):
        """Enable fractional controls at the current cell centers."""
        if self.pose is not None:
            return self
        return self.replace(pose=self.energy.new_zeros((*self.energy.shape, POSE_WIDTH)))

    def oxygen_fraction(self) -> torch.Tensor:
        """Return each body's remaining air supply."""
        return torch.ones_like(self.energy) if self.oxygen is None else self.oxygen


def signal_width(cfg: BodyConfig) -> int:
    """Return the width of the vocal store, including the silent slot in worlds without speech."""
    return max(1, int(cfg.signal_channels))


def signal_array(bodies: Bodies, cfg: BodyConfig) -> torch.Tensor:
    """Read the latest vocal vectors, truncating or padding with silence to fit the configured channels."""
    width = signal_width(cfg)
    if bodies.signal is None:
        return torch.zeros((*bodies.alive.shape, width), device=bodies.pos.device, dtype=torch.float32)
    values = bodies.signal.float()
    if values.shape[-1] < width:
        return torch.nn.functional.pad(values, (0, width - values.shape[-1]))
    return values[..., :width]
