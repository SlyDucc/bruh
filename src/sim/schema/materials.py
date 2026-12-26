"""Catalog schema for the material world (ADR 0012, section 2).

The meaning of each field is in `docs/reference/matter-guide.md`. This module parses the records
of `records.py`, and `checks.py` checks them against each other. The format has these details:

- A catalog is a set of TOML files with `[[material]]` and `[[reaction]]` records. Files are read in sorted
  file-name order, records keep file order, and the first record must be `air` (material id 0).
- Required material fields are `name`, `color`, `state`, and `density`. A missing `*_into` field means no change, a
  missing `temp_high` means +inf, and a missing `temp_low` means -inf. `start_temp` defaults to 20, `heat_capacity`
  to 1000.0 joules per kilogram per kelvin, and `transparency` to 0.0.
- `density` and `conductivity` are in SI units. Rates, `flammability` included, are per second, and `burn_heat` is
  in degrees per second. The compiler turns rates into per-tick chances.
- An emit rule is a `[[material.emit]]` table with `product`, `direction` (`up`, `down`, `any`, or `self`),
  `rate_per_s` (alias `rate`), `need` (a material name or absent for any), `temp_min`, and `temp_max`.
"""

from __future__ import annotations

import tomllib
from dataclasses import fields
from math import isfinite
from pathlib import Path
from typing import Any

from sim.schema.base import (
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
from sim.schema.checks import check_catalog
from sim.schema.reactions import EmitRule, ReactionRecord, _parse_emit, _parse_reaction
from sim.schema.records import INTO_FIELDS, Catalog, MaterialRecord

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


def _check_counters(file: str, name: str, ints: dict[str, int]) -> None:
    """Raise CatalogError for a tick count that the uint8 cell counters cannot hold."""
    for key in ("burn_ticks", "max_age"):
        if not 0 <= ints[key] <= 255:
            _fail(file, name, key, f"expected 0 to 255 ticks, got {ints[key]}")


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
    names = {k: _opt_name(raw, k, file, name) for k in INTO_FIELDS}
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
    name, state_raw, tags_raw = raw["name"], raw["state"], raw.get("tags", [])
    if not isinstance(name, str) or not name:
        _fail(file, label, "name", f"expected a non-empty name, got {name!r}")
    if not isinstance(state_raw, str) or state_raw not in STATE_BY_NAME:
        _fail(file, label, "state", f"expected one of {sorted(STATE_BY_NAME)}, got {state_raw!r}")
    if not isinstance(tags_raw, list) or any(not isinstance(t, str) for t in tags_raw):
        _fail(file, label, "tags", f"expected a list of strings, got {tags_raw!r}")
    return name, state_raw, tags_raw


def _parse_thermal_fields(raw: Any, file: str, name: str) -> tuple[float, float]:
    heat_capacity = _as_float(raw.get("heat_capacity", 1000.0), file, name, "heat_capacity")
    if heat_capacity < 0.0:
        _fail(file, name, "heat_capacity", f"heat_capacity must not be negative, got {heat_capacity}")
    transparency = _as_float(raw.get("transparency", 0.0), file, name, "transparency")
    if not 0.0 <= transparency <= 1.0:
        _fail(file, name, "transparency", f"transparency must be from 0 to 1, got {transparency}")
    return heat_capacity, transparency


def _parse_chem_flags(raw: Any, file: str, name: str) -> tuple[dict, dict, dict]:
    floats = {k: _as_float(raw.get(k, 0.0), file, name, k) for k in _FLOAT_FIELDS}
    if not 0.0 <= floats["water_capacity"] <= 1.0:
        _fail(file, name, "water_capacity", f"expected 0 to 1, got {floats['water_capacity']}")
    for key in ("water_wicking", "evap_rate"):
        if not isfinite(floats[key]) or floats[key] < 0.0:
            _fail(file, name, key, f"expected nonnegative finite value, got {floats[key]}")
    ints = {k: _as_int(raw.get(k, 0), file, name, k) for k in _INT_FIELDS}
    _check_span(file, name, ints["span"])
    _check_counters(file, name, ints)
    steps = _as_int(raw.get("dig_steps", 1), file, name, "dig_steps")
    energy = _as_float(raw.get("dig_energy", 0.5), file, name, "dig_energy")
    if not 1 <= steps <= 255:
        _fail(file, name, "dig_steps", "expected 1 to 255 dig actions")
    if not isfinite(energy) or energy <= 0:
        _fail(file, name, "dig_energy", "expected positive finite energy")
    ints["dig_steps"], floats["dig_energy"] = steps, energy
    bools = {k: _as_bool(raw.get(k, False), file, name, k) for k in _BOOL_FIELDS}
    return floats, ints, bools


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
    check_catalog(catalog)
    return catalog
