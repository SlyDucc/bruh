"""Catalog schema for the material world (ADR 0012, section 2).

A catalog is a set of TOML files with `[[material]]` and `[[reaction]]`
records. Files are read in sorted file-name order, records keep file
order, and the first record must be `air` (material id 0). Required
material fields are `name`, `color`, `state`, and `density`. All other
fields have defaults: a missing `*_into` field means no change, a
missing `temp_high` means +inf, a missing `temp_low` means -inf, and
the default `start_temp` is 20. Catalog rates are per second, and
`flammability` is a rate per second in the catalog. The compiler turns
rates into per-tick chances.

Physical units: `density` and `conductivity` are in SI units
(kilograms per cubic meter and watts per meter per kelvin).
`heat_capacity` is in joules per kilogram per kelvin and defaults to
1000.0. `transparency` is a fraction from 0 to 1 for light and
defaults to 0.0. `burn_heat` is in degrees per second; the fire pass
multiplies it by `tick_s` to get degrees per tick.

An emit rule is a `[[material.emit]]` table with `product`,
`direction` (`up`, `down`, `any`, or `self`), `rate_per_s` (alias
`rate`), `need` (a material name or absent for any), `temp_min`, and
`temp_max`. This module uses only the standard library plus
`base` and `reactions` (also layer 1), imported at the
top. The shared constants and field helpers live in `base`.
The reaction and emit record types live in `reactions`; this
module re-exports them, so existing imports from `schema` keep
working.
"""

from __future__ import annotations

import tomllib
from collections import Counter
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path
from typing import Any

from .base import (
    ANY,
    DIRECTION_BY_NAME,
    DOWN,
    E_MAX,
    GAS,
    K_REACT,
    LIQUID,
    N_MAX,
    POWDER,
    SELF,
    SOLID,
    STATE_BY_NAME,
    UNSUPPORTED_BREAK,
    UNSUPPORTED_BY_NAME,
    UNSUPPORTED_FALL,
    UP,
    CatalogError,
    _as_bool,
    _as_float,
    _as_int,
    _fail,
    _opt_float,
    _opt_name,
)
from .reactions import EmitRule, ReactionRecord, _parse_emit, _parse_reaction

__all__ = [
    "ANY",
    "DIRECTION_BY_NAME",
    "DOWN",
    "E_MAX",
    "GAS",
    "K_REACT",
    "LIQUID",
    "N_MAX",
    "POWDER",
    "SELF",
    "SOLID",
    "STATE_BY_NAME",
    "UNSUPPORTED_BREAK",
    "UNSUPPORTED_BY_NAME",
    "UNSUPPORTED_FALL",
    "UP",
    "Catalog",
    "CatalogError",
    "EmitRule",
    "MaterialRecord",
    "ReactionRecord",
    "parse_catalog_files",
    "resolve_catalog_files",
]
_INTO_FIELDS = ("break_into", "high_into", "low_into", "burn_into", "charged_into", "age_into")
_FLOAT_FIELDS = (
    "mass",
    "viscosity",
    "hardness",
    "conductivity",
    "flammability",
    "burn_heat",
    "odor",
    "energy",
    "toxicity",
    "damage",
    "water_capacity",
    "water_wicking",
    "evap_rate",
)
_INT_FIELDS = ("span", "burn_ticks", "max_age")
_BOOL_FIELDS = ("conducts", "carryable", "edible", "submerges", "water_source")


@dataclass(frozen=True)
class MaterialRecord:
    """One material record with every catalog field."""

    name: str
    color: tuple[int, int, int]
    state: int
    density: float
    tags: tuple[str, ...] = ()
    mass: float = 0.0
    viscosity: float = 0.0
    hardness: float = 0.0
    dig_steps: int = 1
    dig_energy: float = 0.5
    edible: bool = False
    submerges: bool = False
    span: int = 0
    break_into: str | None = None
    unsupported: int = UNSUPPORTED_FALL
    start_temp: float = 20.0
    conductivity: float = 0.0
    heat_capacity: float = 1000.0
    transparency: float = 0.0
    temp_high: float | None = None
    high_into: str | None = None
    temp_low: float | None = None
    low_into: str | None = None
    flammability: float = 0.0
    burn_ticks: int = 0
    burn_into: str | None = None
    burn_heat: float = 0.0
    conducts: bool = False
    charged_into: str | None = None
    emit: tuple[EmitRule, ...] = ()
    max_age: int = 0
    age_into: str | None = None
    odor: float = 0.0
    energy: float = 0.0
    toxicity: float = 0.0
    damage: float = 0.0
    carryable: bool = False
    water_capacity: float = 0.0
    water_wicking: float = 0.0
    water_source: bool = False
    evap_rate: float = 0.0
    source_file: str = field(default="", compare=False)


@dataclass(frozen=True)
class Catalog:
    """A parsed and validated catalog."""

    materials: tuple[MaterialRecord, ...]
    reactions: tuple[ReactionRecord, ...]


_MATERIAL_KEYS = {f.name for f in fields(MaterialRecord)} - {"source_file"}


def _parse_color(value: Any, file: str, material: str) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        _fail(file, material, "color", f"expected 3 integers from 0 to 255, got {value!r}")
    parts = [_as_int(part, file, material, "color") for part in value]
    if any(not 0 <= part <= 255 for part in parts):
        _fail(file, material, "color", f"expected 3 integers from 0 to 255, got {value!r}")
    return (parts[0], parts[1], parts[2])


def _check_span(file: str, name: str, span: int) -> None:
    """Raise CatalogError when a material span is negative."""
    if span < 0:
        _fail(file, name, "span", f"span must not be negative, got {span}")


def _parse_material(raw: Any, file: str, index: int) -> MaterialRecord:
    material = raw.get("name") if isinstance(raw, dict) else None
    label = material if isinstance(material, str) and material else f"<material {index}>"
    if not isinstance(raw, dict):
        _fail(file, label, "material", f"material record must be a table, got {raw!r}")
    for key in sorted(raw):
        if key not in _MATERIAL_KEYS:
            _fail(file, label, key, "unknown field")
    for required in ("name", "color", "state", "density"):
        if raw.get(required) is None:
            _fail(file, label, required, "missing required field")
    name, state_raw, tags_raw = _parse_material_head(raw, file, label)
    density = _as_float(raw["density"], file, name, "density")
    if density < 0.0:
        _fail(file, name, "density", f"density must not be negative, got {density}")
    heat_capacity, transparency = _parse_thermal_fields(raw, file, name)
    floats, ints, bools = _parse_chem_flags(raw, file, name)
    names = {k: _opt_name(raw, k, file, name) for k in _INTO_FIELDS}
    phases = {k: _opt_float(raw, k, file, name) for k in ("temp_high", "temp_low")}
    start_temp = _opt_float(raw, "start_temp", file, name)
    unsupported_raw = raw.get("unsupported", "fall")
    if not isinstance(unsupported_raw, str) or unsupported_raw not in UNSUPPORTED_BY_NAME:
        _fail(file, name, "unsupported", f"expected one of {sorted(UNSUPPORTED_BY_NAME)}, got {unsupported_raw!r}")
    unsupported = UNSUPPORTED_BY_NAME[unsupported_raw]
    if unsupported == UNSUPPORTED_BREAK and names["break_into"] is None:
        _fail(file, name, "unsupported", "unsupported='break' requires break_into")
    data: dict[str, Any] = {
        "name": name,
        "color": _parse_color(raw["color"], file, name),
        "state": STATE_BY_NAME[state_raw],
        "density": density,
        "tags": tuple(tags_raw),
        "start_temp": 20.0 if start_temp is None else start_temp,
        "heat_capacity": heat_capacity,
        "transparency": transparency,
        "unsupported": unsupported,
        "emit": _parse_emit(raw.get("emit"), file, name),
        "source_file": file,
        "high_into": names.pop("high_into"),
        "low_into": names.pop("low_into"),
    }
    for part in (floats, ints, bools, names, phases):
        data.update(part)
    return MaterialRecord(**data)


def _parse_material_head(raw: Any, file: str, label: str) -> tuple[str, str, list]:
    """Validate the name, state, and tags fields of one material record."""
    name, state_raw, tags_raw = raw["name"], raw["state"], raw.get("tags", [])
    if not isinstance(name, str) or not name:
        _fail(file, label, "name", f"expected a non-empty name, got {name!r}")
    if not isinstance(state_raw, str) or state_raw not in STATE_BY_NAME:
        _fail(file, label, "state", f"expected one of {sorted(STATE_BY_NAME)}, got {state_raw!r}")
    if not isinstance(tags_raw, list) or any(not isinstance(t, str) for t in tags_raw):
        _fail(file, label, "tags", f"expected a list of strings, got {tags_raw!r}")
    return name, state_raw, tags_raw


def _parse_thermal_fields(raw: Any, file: str, name: str) -> tuple[float, float]:
    """Parse and validate `heat_capacity` and `transparency` for one material."""
    heat_capacity = _as_float(raw.get("heat_capacity", 1000.0), file, name, "heat_capacity")
    if heat_capacity < 0.0:
        _fail(file, name, "heat_capacity", f"heat_capacity must not be negative, got {heat_capacity}")
    transparency = _as_float(raw.get("transparency", 0.0), file, name, "transparency")
    if not 0.0 <= transparency <= 1.0:
        _fail(file, name, "transparency", f"transparency must be from 0 to 1, got {transparency}")
    return heat_capacity, transparency


def _parse_chem_flags(raw: Any, file: str, name: str) -> tuple[dict, dict, dict]:
    """Parse and validate the float, int, and bool flag fields for one material."""
    floats = {k: _as_float(raw.get(k, 0.0), file, name, k) for k in _FLOAT_FIELDS}
    if not 0.0 <= floats["water_capacity"] <= 1.0:
        _fail(file, name, "water_capacity", f"expected 0 to 1, got {floats['water_capacity']}")
    for key in ("water_wicking", "evap_rate"):
        if not isfinite(floats[key]) or floats[key] < 0.0:
            _fail(file, name, key, f"expected nonnegative finite value, got {floats[key]}")
    ints = {k: _as_int(raw.get(k, 0), file, name, k) for k in _INT_FIELDS}
    _check_span(file, name, ints["span"])
    steps = _as_int(raw.get("dig_steps", 1), file, name, "dig_steps")
    energy = _as_float(raw.get("dig_energy", 0.5), file, name, "dig_energy")
    if not 1 <= steps <= 255:
        _fail(file, name, "dig_steps", "expected 1 to 255 dig actions")
    if not isfinite(energy) or energy <= 0:
        _fail(file, name, "dig_energy", "expected positive finite energy")
    ints["dig_steps"], floats["dig_energy"] = steps, energy
    bools = {k: _as_bool(raw.get(k, False), file, name, k) for k in _BOOL_FIELDS}
    return floats, ints, bools


def _check_names(catalog: Catalog) -> None:
    seen: dict[str, str] = {}
    for position, material in enumerate(catalog.materials):
        if position >= N_MAX:
            _fail(material.source_file, material.name, "name", f"catalog has more than N_MAX={N_MAX} materials")
        if material.name in seen:
            _fail(
                material.source_file,
                material.name,
                "name",
                f"duplicate material name, first defined in {seen[material.name]}",
            )
        seen[material.name] = material.source_file
    if not catalog.materials:
        _fail("<catalog>", "<none>", "name", "catalog has no materials, first material must be 'air'")
    first = catalog.materials[0]
    if first.name != "air":
        _fail(
            first.source_file,
            first.name,
            "name",
            "first material must be 'air' so air gets id 0, got '" + first.name + "'",
        )


def _check_references(catalog: Catalog) -> None:
    names = {material.name for material in catalog.materials}
    for material in catalog.materials:
        for field_name in _INTO_FIELDS:
            target = getattr(material, field_name)
            if target is not None and target not in names:
                _fail(material.source_file, material.name, field_name, f"unknown material '{target}'")
        for rule in material.emit:
            if rule.product not in names:
                _fail(material.source_file, material.name, "emit.product", f"unknown material '{rule.product}'")
            if rule.need is not None and rule.need not in names:
                _fail(material.source_file, material.name, "emit.need", f"unknown material '{rule.need}'")
            if rule.need_below is not None and rule.need_below not in names:
                _fail(material.source_file, material.name, "emit.need_below", f"unknown material '{rule.need_below}'")
    for reaction in catalog.reactions:
        for field_name in ("a", "b", "prod_a", "prod_b"):
            target = getattr(reaction, field_name)
            if target not in names:
                _fail(reaction.source_file, reaction.a, field_name, f"unknown material '{target}'")


def _check_reaction_counts(catalog: Catalog) -> None:
    counts: Counter[tuple[str, str]] = Counter()
    for reaction in catalog.reactions:
        pair = (reaction.a, reaction.b)
        counts[pair] += 1
        if counts[pair] > K_REACT:
            _fail(
                reaction.source_file,
                reaction.a,
                "reactions",
                f"more than K_REACT={K_REACT} reactions for ordered pair {pair}",
            )


def resolve_catalog_files(dir_or_path: str | Path) -> tuple[Path, ...]:
    """Resolve a catalog directory or file to sorted TOML file paths."""
    path = Path(dir_or_path)
    if path.is_dir():
        return tuple(sorted(path.glob("*.toml"), key=lambda p: p.name))
    if path.is_file():
        return (path,)
    _fail(str(path), "<catalog>", "path", "catalog path does not exist")


def parse_catalog_files(paths: Any) -> Catalog:
    """Parse TOML catalog files in order and validate the whole catalog.

    Each file may hold `[[material]]` and `[[reaction]]` tables. The
    plural keys `[[materials]]` and `[[reactions]]` are also accepted.
    """
    materials: list[MaterialRecord] = []
    reactions: list[ReactionRecord] = []
    for path in paths:
        file = Path(path).name
        try:
            with open(path, "rb") as handle:
                data = tomllib.load(handle)
        except tomllib.TOMLDecodeError as error:
            _fail(file, "<catalog>", "toml", f"invalid TOML: {error}")
        for key in sorted(data):
            if key not in ("material", "materials", "reaction", "reactions"):
                _fail(file, "<catalog>", key, "unknown top-level key")
        for raw in data.get("material", []) + data.get("materials", []):
            materials.append(_parse_material(raw, file, len(materials)))
        for raw in data.get("reaction", []) + data.get("reactions", []):
            reactions.append(_parse_reaction(raw, file, len(reactions)))
    catalog = Catalog(tuple(materials), tuple(reactions))
    _check_names(catalog)
    _check_references(catalog)
    _check_reaction_counts(catalog)
    return catalog
