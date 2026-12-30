"""Supply seasonal air and vegetation temperatures to ordinary Sim worlds with high rock outcrops."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel


@dataclass(frozen=True)
class Climate:
    """One moving daylight cycle per year, with independently controllable winter weather."""

    period: int
    low: float = -3.0
    reach: int = 7
    reverse: bool = False
    offset: int = 0

    def __post_init__(self):
        if self.period < 1 or self.reach < 1 or not np.isfinite(self.low) or self.low > 20:
            raise ValueError("Expected positive period and reach and a finite winter low at most 20")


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


def season(step: Tensor, climate: Climate):
    """Spend a quarter year at the low, with ramps on either side and a warm start and end."""
    time = step.to(torch.long) + climate.offset
    year = time // climate.period
    phase = (time % climate.period).float() / climate.period
    chill = (2 - 8 * (phase - 0.5).abs()).clamp(0, 1)
    return year, chill


def _temperature(material, temp, field, affected):
    # Growth and consumption can change the affected cells even while the air temperature is constant.
    mask = material == affected[0]
    for kind in affected[1:]:
        mask = mask | (material == kind)
    return torch.where(mask, field[:, :, None, :].to(temp.dtype), temp)


@dataclass(frozen=True)
class Weather:
    climate: Climate
    protection: Tensor
    affected: tuple[int, ...]

    @classmethod
    def prepare(cls, climate, cells, chem, seeds):
        """Use the initial high terrain as a fixed windbreak throughout an episode."""
        rock = cells.material[:, :, -2, :] == chem.names.index("rock")
        shadow = wind_shadows(rock, climate.reach)
        winds = np.array([np.random.default_rng([int(seed), 7051]).integers(4) for seed in seeds])
        winds ^= int(climate.reverse)
        index = torch.as_tensor(np.stack((winds, winds ^ 1), 1), device=rock.device)
        protection = shadow[torch.arange(len(seeds), device=rock.device)[:, None], index]
        affected = tuple(chem.names.index(k) for k in ("air", "plant", "seed", "fruit"))
        return cls(climate, protection, affected)

    def field(self, step):
        year, chill = season(step, self.climate)
        even, odd = self.protection.unbind(1)
        shadow = torch.where((year % 2 == 0)[:, None, None], even, odd)
        # This prescribed atmospheric input leaves 25 percent of the cooling at the nearest lee cell.
        drop = (20 - self.climate.low) * chill[:, None, None]
        return 20 - drop * (1 - 0.75 * shadow), shadow

    def apply(self, state):
        """Expose the normal sensors and native growth and settlement passes to the same temperatures."""
        field, shadow = self.field(state.step)
        cells = state.cells
        update = cuda_kernel(_temperature) if cells.material.is_cuda else _temperature
        temp = update(cells.material, cells.temp, field, self.affected)
        return state.replace(cells=cells.replace(temp=temp)), shadow
