"""Drive outdoor temperature and wind from the seasonal clock, including legacy recordings."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel
from evolutionary_neural_networks.sim_adapter.chemistry import POWDER, SOLID
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS, Airflow, HeatExchange

_AIRFLOW = {
    "exchange-v5": Airflow.VENTILATED,
    "exchange-v4": Airflow.VENTILATED,
    "exchange-v3": Airflow.VENTILATED,
    "exchange-v2": Airflow.BYPASS,
    "exchange-v1": Airflow.SINGLE_RAY,
}
HEAT_MODELS = (*_AIRFLOW, "legacy")
LOSS_MODELS = {"exchange-v4", "exchange-v5"}


@dataclass(frozen=True)
class Climate:
    """Air temperature, wind, and solar forcing on a clock independent of regional daylight."""

    period: int
    low: float = -3.0
    reach: int = HeatExchange.reach
    reverse: bool = False
    offset: int = 0
    dynamic_shelter: bool = True
    reciprocal_phase: bool = True
    heat_model: str = HEAT_MODELS[0]
    wind_speed: float = HeatExchange.wind_speed
    insulation: float = HeatExchange.insulation
    heat_per_energy: float = HeatExchange.heat_per_energy
    max_shiver: float = HeatExchange.max_shiver
    summer_steps: int = 0
    max_active: float = 0.0
    high: float | None = None
    solar_peak: float = 0.0
    daylight_period: int | None = None
    wind_turn_steps: int = 0

    @property
    def year_steps(self):
        """An optional delay followed by one outdoor weather cycle."""
        return self.period + self.summer_steps

    @property
    def daylight_steps(self):
        """Follow the original annual cycle unless the native daylight clock is set separately."""
        return self.year_steps if self.daylight_period is None else self.daylight_period

    def _check_weather(self):
        if type(self.wind_turn_steps) is not int or self.wind_turn_steps < 0:
            raise ValueError("Use a nonnegative integer for the steps between wind turns")
        if self.wind_turn_steps and not self.dynamic_shelter:
            raise ValueError("Changing wind direction requires live shelter geometry")
        if type(self.daylight_steps) is not int or not 0 <= self.daylight_steps <= np.iinfo(np.int32).max:
            raise ValueError("Expected a nonnegative daylight period within the native clock range")
        if not 0 <= self.solar_peak <= torch.finfo(torch.float32).max:
            raise ValueError("Expected a finite nonnegative solar peak in body degrees per step")
        if self.solar_peak and self.heat_model == "legacy":
            raise ValueError("Solar heating needs body heat exchange")
        limit = torch.finfo(torch.bfloat16).max
        if self.high is None:
            if not -limit <= self.low <= 20:
                raise ValueError("Expected a finite winter low at most 20 degrees Celsius")
        elif not -limit <= self.low <= self.high <= limit or self.high - self.low > torch.finfo(torch.float32).max:
            raise ValueError("Expected finite temperatures in degrees Celsius with low at most high")

    def __post_init__(self):
        if type(self.summer_steps) is not int or self.summer_steps < 0:
            raise ValueError("Extra summer steps must be a nonnegative integer")
        if self.period < 1 or self.reach < 1:
            raise ValueError("Expected positive period and reach")
        self._check_weather()
        if type(self.dynamic_shelter) is not bool:
            raise ValueError("Expected a boolean dynamic_shelter setting")
        if self.heat_model not in HEAT_MODELS:
            raise ValueError("Unknown heat model")
        if self.heat_model != "legacy" and not self.dynamic_shelter:
            raise ValueError("Heat exchange needs the current shelter geometry")
        if not 0 <= self.insulation <= 1:
            raise ValueError("Insulation must be between 0 and 1")
        limit = torch.finfo(torch.float32).max
        if self.max_active and self.heat_model == "legacy":
            raise ValueError("Voluntary heating needs heat exchange")
        if not all(
            0 <= value <= limit for value in (self.wind_speed, self.heat_per_energy, self.max_shiver, self.max_active)
        ):
            raise ValueError("Expected finite nonnegative wind speed, heat per energy and heating costs")


def wind_shadows(rock: Tensor, reach: int) -> Tensor:
    """Return the largest attenuation from an upwind cliff, excluding shell and wraparound."""
    nx, nz = rock.shape[-2:]
    if not 0 < reach < min(nx, nz):
        raise ValueError("Wind reach must fit inside the map")
    shadows = []
    for axis in (1, 2):
        for sign in (1, -1):
            attenuation = torch.zeros_like(rock, dtype=torch.float32)
            for distance in range(1, reach + 1):
                blockers = rock.roll(sign * distance, axis)
                boundary = 0 if sign > 0 else rock.shape[axis] - distance
                blockers.narrow(axis, boundary, distance).fill_(False)
                effect = blockers * (1 - (distance - 1) / reach)
                attenuation = torch.maximum(attenuation, effect)
            shadows.append(attenuation)
    return torch.stack(shadows, 1)


def winter_windows(climate: Climate, steps: int):
    """Yield the cycle, peak mask and last step of each weather wave, including partial cycles."""
    year, tick = np.divmod(np.arange(steps) + climate.offset, climate.year_steps)
    phase = tick - climate.summer_steps
    for cycle in np.unique(year):
        peak = (year == cycle) & (8 * phase >= 3 * climate.period) & (8 * phase <= 5 * climate.period)
        if peak.any():
            thaw = np.flatnonzero((year == cycle) & (phase == (3 * climate.period - 1) // 4))
            yield int(cycle), peak, int(thaw[0]) if len(thaw) else None


def season(step: Tensor, climate: Climate):
    """Delay the first ramp each year without changing the duration of either ramp or the peak."""
    time = step.to(torch.long) + climate.offset
    year = time // climate.year_steps
    # CUDA scalar division rounds the reciprocal before multiplying. One ulp can change bfloat16 air temperature.
    tick = (time % climate.year_steps - climate.summer_steps).clamp_min(0).float()
    phase = tick * (1.0 / climate.period) if climate.reciprocal_phase else tick / climate.period
    wave = (2 - 8 * (phase - 0.5).abs()).clamp(0, 1)
    return year, wave


def _temperature(material, temp, field, affected):
    # Growth and consumption can change the affected cells even while the air temperature is constant.
    mask = material == affected[0]
    for kind in affected[1:]:
        mask = mask | (material == kind)
    if field.ndim == 3:
        field = field[:, :, None, :]
    return torch.where(mask, field.to(temp.dtype), temp)


def windbreaks(chem):
    """Loose soil and stacked blocks interrupt wind. The crop canopy remains permeable."""
    return ((chem.state == SOLID) | (chem.state == POWDER)) & ~chem.edible.bool()


def _live_shadow(material, barriers, wind, reach):
    """Look upwind at the height of each cell, stopping before the outer shell."""
    _, nx, ny, nz = material.shape
    sites = torch.arange(nx * ny * nz, device=material.device)
    along_x = wind[:, None] < 2
    positive = (wind[:, None] & 1) == 0
    offset = torch.where(along_x, sites // (ny * nz), sites % nz)
    extent = torch.where(along_x, nx, nz)
    limit = torch.where(positive, offset - 1, extent - 2 - offset)
    stride = torch.where(along_x, ny * nz, 1) * torch.where(positive, -1, 1)
    obstacle = barriers[material.long()].flatten(1)
    strength = torch.zeros_like(obstacle, dtype=torch.float32)
    for distance in range(1, reach + 1):
        index = (sites + distance * stride).clamp(0, sites.numel() - 1)
        hit = (limit >= distance) & obstacle.gather(1, index)
        strength = torch.maximum(strength, hit * (1 - (distance - 1) / reach))
    return strength.view_as(material)


@dataclass(frozen=True)
class Weather:
    climate: Climate
    protection: Tensor
    affected: tuple[int, ...]
    wind: Tensor | None = None
    barriers: Tensor | None = None
    turns: tuple[Tensor, Tensor] | None = None

    @classmethod
    def prepare(cls, climate, cells, chem, seeds):
        """Keep the original cliff map for old recordings and as a fixed reference for analysis."""
        rock = cells.material[:, :, -2, :] == chem.names.index("rock")
        shadow = wind_shadows(rock, climate.reach)
        winds = np.array([np.random.default_rng([int(seed), 7051]).integers(4) for seed in seeds])
        winds ^= int(climate.reverse)
        index = torch.as_tensor(np.stack((winds, winds ^ 1), 1), device=rock.device)
        protection = shadow[torch.arange(len(seeds), device=rock.device)[:, None], index]
        affected = tuple(chem.names.index(k) for k in ("air", "plant", "seed", "fruit"))
        turns = None
        if climate.wind_turn_steps:
            # Independent streams keep the initial wind and the terrain paired across weather settings.
            draws = [np.random.default_rng([int(seed), 7052]).integers([climate.wind_turn_steps, 2]) for seed in seeds]
            phase, sense = torch.as_tensor(np.array(draws), device=rock.device).unbind(1)
            turns = phase, 2 * sense - 1
        if climate.heat_model != "legacy":
            return cls(climate, protection, (), index[:, 0], turns=turns)
        if not climate.dynamic_shelter:
            return cls(climate, protection, affected)
        return cls(climate, protection, affected, index[:, 0], windbreaks(chem), turns)

    def direction(self, step, year):
        """Use the original annual reversal or follow a world-specific sequence of quarter turns."""
        if self.wind is None:
            raise ValueError("Live wind requires initial directions")
        if self.turns is None:
            return self.wind ^ (year & 1)
        phase, sense = self.turns
        elapsed = (step.long() + self.climate.offset + phase) // self.climate.wind_turn_steps
        # Sim orders opposite directions together (+x, -x, +z, -z). Rotate in compass order.
        heading = (self.wind >> 1) + 2 * (self.wind & 1) + sense * elapsed
        return 2 * (heading & 1) + ((heading >> 1) & 1)

    def field(self, step, material=None):
        if self.climate.heat_model != "legacy":
            raise ValueError("Only legacy weather prescribes a temperature at every cell")
        year, wave = season(step, self.climate)
        if self.wind is None:
            even, odd = self.protection.unbind(1)
            shadow = torch.where((year % 2 == 0)[:, None, None], even, odd)
        else:
            if material is None:
                raise ValueError("Live wind requires the current terrain")
            shade = cuda_kernel(_live_shadow) if material.is_cuda else _live_shadow
            shadow = shade(material, self.barriers, self.direction(step, year), self.climate.reach)
        # Legacy recordings prescribe temperatures directly, retaining 25 percent of the change in the nearest lee.
        cfg = self.climate
        base, peak = (20, cfg.low) if cfg.high is None else (cfg.low, cfg.high)
        drop = (base - peak) * wave.view(-1, *([1] * (shadow.ndim - 1)))
        return base - drop * (1 - 0.75 * shadow), shadow

    def apply(self, state):
        """Leave stored heat in the sensed frame until Sim advances the material and body temperatures."""
        cfg = self.climate
        if cfg.heat_model != "legacy":
            year, wave = season(state.step, cfg)
            outdoor = 20 - (20 - cfg.low) * wave if cfg.high is None else cfg.low + (cfg.high - cfg.low) * wave
            return state, HeatExchange(
                outdoor,
                self.direction(state.step, year).int(),
                state.bodies.energy.new_empty((*state.bodies.energy.shape, len(HEAT_FIELDS))),
                cfg.reach,
                cfg.wind_speed,
                cfg.insulation,
                cfg.heat_per_energy,
                cfg.max_shiver,
                airflow=_AIRFLOW[cfg.heat_model],
                loss_response=cfg.heat_model in LOSS_MODELS,
                simultaneous=cfg.heat_model == "exchange-v5",
                max_active=cfg.max_active,
                solar=cfg.solar_peak * wave if cfg.solar_peak else None,
                solar_gain=torch.empty_like(state.bodies.energy) if cfg.solar_peak else None,
            )
        cells = state.cells
        field, shadow = self.field(state.step, cells.material)
        update = cuda_kernel(_temperature) if cells.material.is_cuda else _temperature
        temp = update(cells.material, cells.temp, field, self.affected)
        return state.replace(cells=cells.replace(temp=temp)), shadow
