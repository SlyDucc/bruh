"""Catalog parameters for the matter Gates 2 to 4 sweep (ADR 0012)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, rate_to_chance
from evolutionary_neural_networks.tensors import updated

from .ecosystem import material_id

__all__ = ["SweepParams", "apply_sweep_params"]

_SWEEP_FIELDS = (
    "heat_speedup",
    "evap_rate",
    "plant_emit_rate",
    "plant_max_age",
    "flammability_scale",
    "burn_heat_scale",
)


@dataclass(frozen=True)
class SweepParams:
    """One sweep candidate covers heat speed, evaporation rate, fruit production rate, plant age, and two scales."""

    heat_speedup: float
    evap_rate: float
    plant_emit_rate: float
    plant_max_age: int
    flammability_scale: float
    burn_heat_scale: float


def _as_params(params: SweepParams | Mapping) -> SweepParams:
    if isinstance(params, SweepParams):
        return params
    return SweepParams(**{name: params[name] for name in _SWEEP_FIELDS})


def apply_sweep_params(base_chem: Chemistry, params: SweepParams | Mapping) -> Chemistry:
    """Return a new chemistry with the swept fields replaced from `params`.

    Convert rates to per-tick probabilities and scale wood and plant fire properties.
    """
    swept = _as_params(params)
    tick_s = float(base_chem.tick_s)
    plant_id = material_id(base_chem, "plant")
    wood_id = material_id(base_chem, "wood")
    water_id = material_id(base_chem, "water")
    air_id = material_id(base_chem, "air")

    emit_chance = updated(base_chem.emit_chance, (plant_id, 0), rate_to_chance(swept.plant_emit_rate, tick_s))
    chance = updated(base_chem.chance, (water_id, air_id, 0), rate_to_chance(swept.evap_rate, tick_s))
    flammability = base_chem.flammability.clamp(0.0, 1.0)
    burn_heat = base_chem.burn_heat.clone()
    for index in (wood_id, plant_id):
        flammability[index] *= swept.flammability_scale
        burn_heat[index] *= swept.burn_heat_scale
    return base_chem.replace(
        heat_speedup=base_chem.heat_speedup.new_tensor(float(swept.heat_speedup)),
        chance=chance,
        emit_chance=emit_chance,
        flammability=flammability.clamp_(0.0, 1.0),
        burn_heat=burn_heat,
        max_age=updated(base_chem.max_age, plant_id, int(swept.plant_max_age)),
    )
