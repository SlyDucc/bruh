"""Defines the static tables for the matter reference generator."""

from __future__ import annotations

import math
from typing import Any

from evolutionary_neural_networks.matter.schema import DIRECTION_BY_NAME, STATE_BY_NAME, UNSUPPORTED_BY_NAME

STATE_BY_CODE = {code: name for name, code in STATE_BY_NAME.items()}

DIRECTION_BY_CODE = {code: name for name, code in DIRECTION_BY_NAME.items()}

UNSUPPORTED_BY_CODE = {code: name for name, code in UNSUPPORTED_BY_NAME.items()}

GLOSSARY: tuple[tuple[str, str, str], ...] = (
    ("id", "integer index", "Catalog order index. Air has id 0."),
    ("name", "catalog name", "Material name from the catalog."),
    ("state", "enum name and code", "Solid is 0, powder is 1, liquid is 2, and gas is 3."),
    ("color", "RGB triplet, 0 to 255 per part", "Cell color in the catalog."),
    ("density", "kilograms per cubic meter", "Mass density of the material."),
    ("mass", "catalog value, no unit in the schema", "Push checks compare summed push force with this value."),
    ("viscosity", "catalog value, no unit in the schema", "Liquid sideways spread chance falls as viscosity rises."),
    ("hardness", "catalog value, no unit in the schema", "Eat and dig checks compare this value with agent limits."),
    ("span", "cells, integer", "Support distance limit for a solid. Distance over span means unsupported."),
    (
        "break_into",
        "material name or none (-1)",
        "Product when an unsupported break solid breaks, or when dig breaks the cell.",
    ),
    (
        "unsupported",
        "fall or break",
        "Action for an unsupported solid. Fall keeps the cell material and drops it one cell per tick. "
        "Break turns the cell into break_into, so break needs a break_into product.",
    ),
    ("start_temp", "degrees Celsius", "Initial cell temperature for this material."),
    ("conductivity", "watts per meter per kelvin", "Thermal conductivity in the catalog."),
    ("heat_capacity", "joules per kilogram per kelvin", "Heat capacity per unit mass. The catalog default is 1000."),
    ("transparency", "fraction, 0 to 1", "Light transmission fraction for the cell. The compiler clamps the value."),
    (
        "diffusivity",
        "square meters per second",
        "Conductivity divided by density times heat capacity. Zero if a factor is not positive.",
    ),
    ("temp_high", "degrees Celsius or inf", "Heat pass transforms the cell when temperature exceeds this bound."),
    ("high_into", "material name or none (-1)", "Product at the temp_high bound."),
    ("temp_low", "degrees Celsius or -inf", "Heat pass transforms the cell when temperature goes under this bound."),
    ("low_into", "material name or none (-1)", "Product at the temp_low bound."),
    ("flammability", "chance per tick, 0 to 1", "Compiled per-tick chance from the catalog rate per second."),
    ("burn_ticks", "ticks, integer", "Burn counter length after ignition. Zero means the material does not ignite."),
    ("burn_into", "material name or none (-1)", "Product when a burning cell burn counter reaches zero."),
    ("burn_heat", "degrees per second", "Heat a burning cell adds to neighbors, times tick_s per tick."),
    ("conducts", "true or false", "Charge pass diffuses charge through cells of this material."),
    ("charged_into", "material name or none (-1)", "Product when a cell charge becomes nonzero."),
    ("max_age", "ticks, integer", "Age limit for the age transform. Zero means no age transform."),
    ("age_into", "material name or none (-1)", "Product when age reaches max_age."),
    ("odor", "catalog value, no unit in the schema", "Odor amount this material adds to the odor field."),
    ("energy", "catalog value, no unit in the schema", "Food energy an agent gains from this material."),
    (
        "toxicity",
        "catalog value, no unit in the schema",
        "Harm an agent takes from this material. Edible checks need zero toxicity.",
    ),
    ("damage", "catalog value, no unit in the schema", "Contact harm from a cell of this material."),
    ("carryable", "true or false", "Pickup action can carry cells of this material."),
    ("empty", "true or false", "True when catalog tags include empty. Air is the empty material."),
    ("spread_chance", "chance per tick, 0 to 1", "Compiled sideways spread chance from viscosity for liquids."),
    ("a", "material name", "First reaction input in the compiled slot."),
    ("b", "material name", "Second reaction input in the compiled slot."),
    ("slot", "integer index", "Reaction slot index for the ordered input pair."),
    ("prod_a", "material name or none (-1)", "Product for the first input. The catalog validator needs a name."),
    ("prod_b", "material name or none (-1)", "Product for the second input. The catalog validator needs a name."),
    ("chance", "chance per tick, 0 to 1", "Compiled per-tick reaction chance from the catalog rate per second."),
    ("temp_lo", "degrees Celsius or -inf", "Reaction needs cell temperature at this bound or higher."),
    ("temp_hi", "degrees Celsius or inf", "Reaction needs cell temperature at this bound or lower."),
    ("charged_req", "any, false, or true", "Charge requirement code: -1 any, 0 false, 1 true."),
    ("burning_req", "any, false, or true", "Burning requirement code: -1 any, 0 false, 1 true."),
    ("one_way", "true or false", "True lists one direction only. False marks a two-way listed reaction."),
    ("mirror_ok", "true or false", "True marks a compiled mirror slot. The reaction table omits mirror slots."),
    ("emit_product", "material name or none (-1)", "Emit rule product for this material and slot."),
    ("emit_dir", "up, down, any, or self", "Emit direction from the source cell."),
    ("emit_chance", "chance per tick, 0 to 1", "Compiled per-tick emit chance from the catalog rate per second."),
    (
        "emit_need",
        "material name, any, or none (-1)",
        "Neighbor material the emit rule needs. Empty need means any neighbor.",
    ),
    ("emit_temp_lo", "degrees Celsius or -inf", "Emit rule needs cell temperature at this bound or higher."),
    ("emit_temp_hi", "degrees Celsius or inf", "Emit rule needs cell temperature at this bound or lower."),
    ("tick_s", "seconds per tick", "Compile tick length for rate to chance conversion."),
    ("cell_size_m", "meters per cell", "Compile cell size."),
    ("heat_speedup", "dimensionless factor", "Heat diffusion speed factor for the heat pass."),
    ("geo_temp", "degrees Celsius", "Geothermal source temperature for the heat pass."),
    ("sky_temp", "degrees Celsius", "Sky source temperature for the heat pass."),
)

MATERIAL_FIELDS: tuple[str, ...] = (
    "density",
    "mass",
    "viscosity",
    "hardness",
    "span",
    "start_temp",
    "conductivity",
    "heat_capacity",
    "transparency",
    "diffusivity",
    "temp_high",
    "temp_low",
    "flammability",
    "burn_ticks",
    "burn_heat",
    "max_age",
    "odor",
    "energy",
    "toxicity",
    "damage",
)

INTO_FIELDS: tuple[str, ...] = ("break_into", "high_into", "low_into", "burn_into", "charged_into", "age_into")

BOOL_FIELDS: tuple[str, ...] = ("conducts", "carryable", "empty")


def _float(value: Any) -> str:
    number = float(value)
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    if number == 0.0:
        return "0"
    return format(number, ".6g")


def _bool(value: Any) -> str:
    return "true" if bool(value) else "false"


def _name(names: tuple[str, ...], material_id: Any) -> str:
    index = int(material_id)
    return "none (-1)" if index < 0 else names[index]


def _req(value: Any) -> str:
    code = int(value)
    return {-1: "any", 0: "false", 1: "true"}[code]


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " :--- |" * len(header)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines
