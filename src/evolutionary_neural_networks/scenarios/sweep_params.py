"""Catalog sweep parameters for the matter Gates 2 to 4 sweep (ADR 0012).

`SweepParams` holds the eight swept values from brief 144 section 2
as widened by brief 150 section 2c.
`apply_sweep_params` folds them into a compiled `Chemistry` with one
`replace` call, so the base chemistry stays unmodified and the
sweep script can pass each candidate as a traced pytree argument to
one compiled health and recovery function. Rate fields go through
`rate_to_chance` with the base chemistry tick length, as the catalog
compiler does. Flammability and burn heat are scale factors clipped
to sane ranges. Material ids come from `material_id` in the
ecosystem module, the one name lookup helper for scenarios.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax.numpy as jnp

from evolutionary_neural_networks.matter.chemistry import Chemistry, rate_to_chance

from .tasks.ecosystem import material_id

__all__ = ["SweepParams", "apply_sweep_params"]

_SWEEP_FIELDS = (
    "heat_speedup",
    "evap_rate",
    "soil_emit_rate",
    "mud_emit_rate",
    "plant_emit_rate",
    "plant_max_age",
    "flammability_scale",
    "burn_heat_scale",
)


@dataclass(frozen=True)
class SweepParams:
    """One sweep candidate: heat speed, evaporation rate, three emit rates, plant age, and two scales."""

    heat_speedup: float
    evap_rate: float
    soil_emit_rate: float
    mud_emit_rate: float
    plant_emit_rate: float
    plant_max_age: int
    flammability_scale: float
    burn_heat_scale: float


def _as_params(params: SweepParams | Mapping) -> SweepParams:
    if isinstance(params, SweepParams):
        return params
    return SweepParams(**{name: params[name] for name in _SWEEP_FIELDS})


def _scaled(values, index: int, scale: float):
    return values.at[index].set(values[index] * float(scale))


def apply_sweep_params(base_chem: Chemistry, params: SweepParams | Mapping) -> Chemistry:
    """Return a new chemistry with the swept fields replaced from `params`.

    The base chemistry is not modified. Emit slot 0 of soil, mud,
    and plant takes the new rate as a per-tick chance. The plant
    `max_age` becomes the given integer. Wood and plant
    flammability and burn heat scale by the given factors, with
    flammability clipped to a chance in [0, 1]. This runs on the
    host, outside any compiled function.
    """
    swept = _as_params(params)
    tick_s = float(base_chem.tick_s)
    soil_id = material_id(base_chem, "soil")
    mud_id = material_id(base_chem, "mud")
    plant_id = material_id(base_chem, "plant")
    wood_id = material_id(base_chem, "wood")
    water_id = material_id(base_chem, "water")
    air_id = material_id(base_chem, "air")

    emit_chance = base_chem.emit_chance.at[soil_id, 0].set(rate_to_chance(swept.soil_emit_rate, tick_s))
    emit_chance = emit_chance.at[mud_id, 0].set(rate_to_chance(swept.mud_emit_rate, tick_s))
    emit_chance = emit_chance.at[plant_id, 0].set(rate_to_chance(swept.plant_emit_rate, tick_s))

    flammability = jnp.clip(base_chem.flammability, 0.0, 1.0)
    flammability = _scaled(flammability, wood_id, swept.flammability_scale)
    flammability = _scaled(flammability, plant_id, swept.flammability_scale)
    flammability = jnp.clip(flammability, 0.0, 1.0)

    burn_heat = _scaled(base_chem.burn_heat, wood_id, swept.burn_heat_scale)
    burn_heat = _scaled(burn_heat, plant_id, swept.burn_heat_scale)

    max_age = base_chem.max_age.at[plant_id].set(int(swept.plant_max_age))

    chance = base_chem.chance.at[water_id, air_id, 0].set(rate_to_chance(swept.evap_rate, tick_s))

    return base_chem.replace(
        heat_speedup=jnp.asarray(float(swept.heat_speedup), jnp.float32),
        chance=chance,
        emit_chance=emit_chance,
        flammability=flammability,
        burn_heat=burn_heat,
        max_age=max_age,
    )
