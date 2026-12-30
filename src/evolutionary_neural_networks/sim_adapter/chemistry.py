"""Load native Sim material properties into PyTorch tensors for sensors and task overrides."""

import ctypes as ct
import math
from dataclasses import dataclass, replace
from functools import cache
from typing import Self

import numpy as np
import torch
from torch import Tensor

from evolutionary_neural_networks._native import function

SOLID, POWDER, LIQUID, GAS = range(4)
UP, DOWN, ANY, SELF = range(4)
UNSUPPORTED_FALL, UNSUPPORTED_BREAK = range(2)
STATE_BY_NAME = {"solid": SOLID, "powder": POWDER, "liquid": LIQUID, "gas": GAS}
DIRECTION_BY_NAME = {"up": UP, "down": DOWN, "any": ANY, "self": SELF}
UNSUPPORTED_BY_NAME = {"fall": UNSUPPORTED_FALL, "break": UNSUPPORTED_BREAK}


def rate_to_chance(rate_per_s: float, tick_s: float) -> float:
    """Convert a per-second task rate to a probability for one tick."""
    return 1.0 - math.exp(-max(0.0, float(rate_per_s) * float(tick_s)))


@dataclass(frozen=True, eq=False)
class Chemistry:
    """A task's catalog, in the same row order as the linked simulator."""

    names: tuple[str, ...]
    state: Tensor
    density: Tensor
    viscosity: Tensor
    span: Tensor
    break_into: Tensor
    unsupported: Tensor
    start_temp: Tensor
    heat_capacity: Tensor
    transparency: Tensor
    diffusivity: Tensor
    temp_high: Tensor
    high_into: Tensor
    temp_low: Tensor
    low_into: Tensor
    flammability: Tensor
    burn_ticks: Tensor
    burn_into: Tensor
    burn_heat: Tensor
    conducts: Tensor
    charged_into: Tensor
    max_age: Tensor
    age_into: Tensor
    odor: Tensor
    water_capacity: Tensor
    water_source: Tensor
    evap_rate: Tensor
    moisture_pair_g: Tensor
    empty: Tensor
    spread_chance: Tensor
    prod_a: Tensor
    prod_b: Tensor
    chance: Tensor
    temp_lo: Tensor
    temp_hi: Tensor
    charged_req: Tensor
    burning_req: Tensor
    emit_product: Tensor
    emit_dir: Tensor
    emit_chance: Tensor
    emit_need: Tensor
    emit_need_below: Tensor
    emit_min_light: Tensor
    emit_need_moisture_below: Tensor
    emit_consume_moisture_below: Tensor
    emit_temp_lo: Tensor
    emit_temp_hi: Tensor
    tick_s: Tensor
    cell_size_m: Tensor
    heat_speedup: Tensor
    geo_temp: Tensor
    sky_temp: Tensor
    color: Tensor
    mass: Tensor
    hardness: Tensor
    dig_steps: Tensor
    dig_cost: Tensor
    edible: Tensor
    submerges: Tensor
    energy: Tensor
    toxicity: Tensor
    damage: Tensor
    carryable: Tensor

    def replace(self, **updates) -> Self:
        """Share unchanged tables when a task varies material rewards or colors."""
        return replace(self, **updates)

    def cpu(self) -> Self:
        """Reuse CPU tables or copy the current task tables to the host for world generation."""
        if self.state.device.type == "cpu":
            return self
        return self.replace(**{name: getattr(self, name).detach().cpu() for name in catalog_tables()})


class _Table(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("dtype", ct.c_char_p), ("data", ct.c_void_p), ("shape", ct.c_int * 3)]


@cache
def material_names() -> tuple[str, ...]:
    lookup = function("material_name", ct.c_char_p, ct.c_int)
    names = []
    while name := lookup(len(names)):
        names.append(name.decode())
    return tuple(names)


@cache
def catalog_tables() -> dict[str, np.ndarray]:
    """Copy the read-only native defaults once, before any per-experiment changes."""
    types = {b"int8_t": ct.c_int8, b"uint8_t": ct.c_uint8, b"int32_t": ct.c_int32, b"float": ct.c_float}
    booleans = {"empty", "conducts", "water_source", "carryable", "edible", "submerges"}
    tables = function("catalog", ct.POINTER(_Table))()
    if not tables:
        raise RuntimeError("The adapter's catalog order differs from the linked Sim library")
    defaults = {}
    while (field := tables[len(defaults)]).name:
        name = field.name.decode()
        shape = tuple(n for n in field.shape if n)
        array = (types[field.dtype] * math.prod(shape)).from_address(field.data)
        value = np.ctypeslib.as_array(array).reshape(shape)
        defaults[name] = value.astype(bool) if name in booleans else value.copy()
    return defaults


def compile_catalog(*, device=None, fruit_decays_to_seed=True) -> Chemistry:
    """Copy Sim's tables to the requested device and restore earlier settings for old recordings."""
    chem = Chemistry(material_names(), **{k: torch.tensor(v, device=device) for k, v in catalog_tables().items()})
    if not fruit_decays_to_seed:
        # Recordings from Sim 63b000dd depend on the original probability per life pass (test_fruit_decay.py).
        fruit = chem.names.index("fruit")
        chem.age_into[fruit] = chem.names.index("rot")
        chem.emit_product[fruit, 0] = chem.names.index("seed")
        chem.emit_chance[fruit, 0] = 0.024690088
    return chem
