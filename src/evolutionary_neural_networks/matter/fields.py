"""Define the body and grid records shared by the Sim adapter and its clients."""

from dataclasses import dataclass, field

import torch
from torch import Tensor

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


@dataclass(frozen=True)
class BodyConfig:
    """Frozen body constants for one material world."""

    inventory_size: int = 1
    allow_place: bool = True
    initial_energy: float = 100.0
    max_energy: float = 150.0
    max_health: float = 100.0
    initial_temp: float = 20.0
    life_cost: float = 0.25
    move_cost: float = 0.35
    turn_cost: float = 0.05
    eat_cost: float = 0.1
    action_cost: float = 0.5
    signal_cost: float = 0.1
    dig_strength: float = 60.0
    eat_max_hardness: float = 15.0
    push_strength: float = 30.0
    signal_amp: float = 2.0
    passive_move_sound: float = 0.3
    passive_dig_sound: float = 0.6
    temp_comfort_lo: float = 5.0
    temp_comfort_hi: float = 45.0
    temp_harm_rate: float = 0.2
    fire_damage: float = 8.0
    crush_damage: float = 15.0
    starve_damage: float = 4.0
    oxygen_use: float = 1 / 32
    oxygen_recovery: float = 1 / 8
    drown_damage: float = 5.0
    heal_rate: float = 0.5
    health_m_weight: float = 1.0
    signal_channels: int = 0
    allow_signal: bool = True
    allow_hear: bool = True
    hearing_radius: float = 12.0
    parallel_actions: bool = False
    vision_rays: bool = False
    vision_range: int = 24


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
