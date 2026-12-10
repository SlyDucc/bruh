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
`temp_max`. This module uses only the standard library.
"""

import tomllib
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, NoReturn

N_MAX = 256
E_MAX = 3
K_REACT = 2
SOLID = 0
POWDER = 1
LIQUID = 2
GAS = 3
STATE_BY_NAME = {"solid": SOLID, "powder": POWDER, "liquid": LIQUID, "gas": GAS}
UP = 0
DOWN = 1
ANY = 2
SELF = 3
DIRECTION_BY_NAME = {"up": UP, "down": DOWN, "any": ANY, "self": SELF}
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
)
_INT_FIELDS = ("span", "burn_ticks", "max_age")
_BOOL_FIELDS = ("conducts", "carryable")


class CatalogError(ValueError):
    """Raised when a catalog file fails schema validation."""


def _fail(file: str, material: str, field_name: str, detail: str) -> NoReturn:
    """Raise a CatalogError that names the file, material, and field."""
    raise CatalogError(f"{file}: material '{material}': field '{field_name}': {detail}")


@dataclass(frozen=True)
class EmitRule:
    """One emit rule from a material record."""

    product: str
    direction: int = ANY
    rate_per_s: float = 0.0
    need: str | None = None
    temp_min: float | None = None
    temp_max: float | None = None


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
    span: int = 0
    break_into: str | None = None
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
    source_file: str = field(default="", compare=False)


@dataclass(frozen=True)
class ReactionRecord:
    """One contact reaction between two materials."""

    a: str
    b: str
    prod_a: str
    prod_b: str
    rate_per_s: float
    temp_min: float | None = None
    temp_max: float | None = None
    charged: bool | None = None
    burning: bool | None = None
    one_way: bool = False
    source_file: str = field(default="", compare=False)


@dataclass(frozen=True)
class Catalog:
    """A parsed and validated catalog."""

    materials: tuple[MaterialRecord, ...]
    reactions: tuple[ReactionRecord, ...]


_MATERIAL_KEYS = {f.name for f in fields(MaterialRecord)} - {"source_file"}
_REACTION_KEYS = ({f.name for f in fields(ReactionRecord)} - {"source_file"}) | {"rate"}
_EMIT_KEYS = {f.name for f in fields(EmitRule)} | {"rate", "chance_per_s"}


def _as_float(value: Any, file: str, material: str, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(file, material, field_name, f"expected a number, got {value!r}")
    return float(value)


def _as_int(value: Any, file: str, material: str, field_name: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    _fail(file, material, field_name, f"expected an integer, got {value!r}")


def _as_bool(value: Any, file: str, material: str, field_name: str) -> bool:
    if not isinstance(value, bool):
        _fail(file, material, field_name, f"expected true or false, got {value!r}")
    return value


def _opt_float(raw: dict[str, Any], key: str, file: str, material: str) -> float | None:
    return None if raw.get(key) is None else _as_float(raw[key], file, material, key)


def _opt_name(raw: dict[str, Any], key: str, file: str, material: str) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        _fail(file, material, key, f"expected a material name, got {value!r}")
    return value


def _req_name(raw: dict[str, Any], key: str, file: str, material: str) -> str:
    value = _opt_name(raw, key, file, material)
    if value is None:
        _fail(file, material, key, "missing required field")
    return value


def _parse_color(value: Any, file: str, material: str) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        _fail(file, material, "color", f"expected 3 integers from 0 to 255, got {value!r}")
    parts = [_as_int(part, file, material, "color") for part in value]
    if any(not 0 <= part <= 255 for part in parts):
        _fail(file, material, "color", f"expected 3 integers from 0 to 255, got {value!r}")
    return (parts[0], parts[1], parts[2])


def _parse_direction(value: Any, file: str, material: str) -> int:
    if isinstance(value, str) and value.lower() in DIRECTION_BY_NAME:
        return DIRECTION_BY_NAME[value.lower()]
    if isinstance(value, int) and not isinstance(value, bool) and value in (UP, DOWN, ANY, SELF):
        return value
    _fail(file, material, "emit.direction", f"expected up, down, any, or self, got {value!r}")


def _parse_emit_rule(raw: Any, file: str, material: str, index: int) -> EmitRule:
    if not isinstance(raw, dict):
        _fail(file, material, "emit", f"emit rule {index} must be a table, got {raw!r}")
    for key in sorted(raw):
        if key not in _EMIT_KEYS:
            _fail(file, material, f"emit.{key}", "unknown field")
    rate_key = next((k for k in ("rate_per_s", "rate", "chance_per_s") if k in raw), None)
    if rate_key is None:
        _fail(file, material, "emit.rate_per_s", "missing required field")
    rate = _as_float(raw[rate_key], file, material, "emit.rate_per_s")
    if rate < 0.0:
        _fail(file, material, "emit.rate_per_s", f"rate must not be negative, got {rate}")
    return EmitRule(
        product=_req_name(raw, "product", file, material),
        direction=_parse_direction(raw.get("direction", "any"), file, material),
        rate_per_s=rate,
        need=_opt_name(raw, "need", file, material),
        temp_min=_opt_float(raw, "temp_min", file, material),
        temp_max=_opt_float(raw, "temp_max", file, material),
    )


def _parse_emit(value: Any, file: str, material: str) -> tuple[EmitRule, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        _fail(file, material, "emit", f"expected a list of emit rules, got {value!r}")
    if len(value) > E_MAX:
        _fail(file, material, "emit", f"at most E_MAX={E_MAX} emit rules per material, got {len(value)}")
    return tuple(_parse_emit_rule(rule, file, material, i) for i, rule in enumerate(value))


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
    name, state_raw, tags_raw = raw["name"], raw["state"], raw.get("tags", [])
    if not isinstance(name, str) or not name:
        _fail(file, label, "name", f"expected a non-empty name, got {name!r}")
    if not isinstance(state_raw, str) or state_raw not in STATE_BY_NAME:
        _fail(file, label, "state", f"expected one of {sorted(STATE_BY_NAME)}, got {state_raw!r}")
    if not isinstance(tags_raw, list) or any(not isinstance(t, str) for t in tags_raw):
        _fail(file, label, "tags", f"expected a list of strings, got {tags_raw!r}")
    density = _as_float(raw["density"], file, name, "density")
    if density < 0.0:
        _fail(file, name, "density", f"density must not be negative, got {density}")
    heat_capacity = _as_float(raw.get("heat_capacity", 1000.0), file, name, "heat_capacity")
    if heat_capacity < 0.0:
        _fail(file, name, "heat_capacity", f"heat_capacity must not be negative, got {heat_capacity}")
    transparency = _as_float(raw.get("transparency", 0.0), file, name, "transparency")
    if not 0.0 <= transparency <= 1.0:
        _fail(file, name, "transparency", f"transparency must be from 0 to 1, got {transparency}")
    floats = {k: _as_float(raw.get(k, 0.0), file, name, k) for k in _FLOAT_FIELDS}
    ints = {k: _as_int(raw.get(k, 0), file, name, k) for k in _INT_FIELDS}
    bools = {k: _as_bool(raw.get(k, False), file, name, k) for k in _BOOL_FIELDS}
    names = {k: _opt_name(raw, k, file, name) for k in _INTO_FIELDS}
    phases = {k: _opt_float(raw, k, file, name) for k in ("temp_high", "temp_low")}
    start_temp = _opt_float(raw, "start_temp", file, name)
    data: dict[str, Any] = {
        "name": name,
        "color": _parse_color(raw["color"], file, name),
        "state": STATE_BY_NAME[state_raw],
        "density": density,
        "tags": tuple(tags_raw),
        "start_temp": 20.0 if start_temp is None else start_temp,
        "heat_capacity": heat_capacity,
        "transparency": transparency,
        "emit": _parse_emit(raw.get("emit"), file, name),
        "source_file": file,
        "high_into": names.pop("high_into"),
        "low_into": names.pop("low_into"),
    }
    for part in (floats, ints, bools, names, phases):
        data.update(part)
    return MaterialRecord(**data)


def _parse_reaction(raw: Any, file: str, index: int) -> ReactionRecord:
    if not isinstance(raw, dict):
        _fail(file, "<reaction>", "reaction", f"reaction {index} must be a table, got {raw!r}")
    label = raw.get("a") if isinstance(raw.get("a"), str) else "<reaction>"
    for key in sorted(raw):
        if key not in _REACTION_KEYS:
            _fail(file, label, key, "unknown field")
    rate_key = next((k for k in ("rate_per_s", "rate") if k in raw), None)
    if rate_key is None:
        _fail(file, label, "rate_per_s", "missing required field")
    rate = _as_float(raw[rate_key], file, label, "rate_per_s")
    if rate < 0.0:
        _fail(file, label, "rate_per_s", f"rate must not be negative, got {rate}")
    tri = {k: (None if raw.get(k) is None else _as_bool(raw[k], file, label, k)) for k in ("charged", "burning")}
    data: dict[str, Any] = {
        "a": _req_name(raw, "a", file, label),
        "b": _req_name(raw, "b", file, label),
        "prod_a": _req_name(raw, "prod_a", file, label),
        "prod_b": _req_name(raw, "prod_b", file, label),
        "rate_per_s": rate,
        "temp_min": _opt_float(raw, "temp_min", file, label),
        "temp_max": _opt_float(raw, "temp_max", file, label),
        "one_way": _as_bool(raw.get("one_way", False), file, label, "one_way"),
        "source_file": file,
    }
    data.update(tri)
    return ReactionRecord(**data)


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
