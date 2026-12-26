"""Reaction and emit records for the material catalog (ADR 0012, section 2).

The emit rule and the contact reaction records and their TOML
parsing live here. The shared constants and field helpers come from
`base`. This module is layer 1 and imports no other project
module. `materials` imports this module and re-exports the record
types, so imports from `schema` keep working.
"""

from dataclasses import dataclass, field, fields
from typing import Any

from sim.schema.base import (
    ANY,
    DIRECTION_BY_NAME,
    DOWN,
    E_MAX,
    SELF,
    UP,
    _as_bool,
    _as_float,
    _fail,
    _opt_float,
    _opt_name,
    _req_name,
)


@dataclass(frozen=True)
class EmitRule:
    """One emit rule from a material record."""

    product: str
    direction: int = ANY
    rate_per_s: float = 0.0
    need: str | None = None
    need_below: str | None = None
    min_light: float = 0.0
    need_moisture_below: float = 0.0
    consume_moisture_below: float = 0.0
    temp_min: float | None = None
    temp_max: float | None = None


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


_REACTION_KEYS = ({f.name for f in fields(ReactionRecord)} - {"source_file"}) | {"rate"}
_EMIT_KEYS = {f.name for f in fields(EmitRule)} | {"rate", "chance_per_s"}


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
    unit_fields = {}
    for key in ("min_light", "need_moisture_below", "consume_moisture_below"):
        val = _as_float(raw.get(key, 0.0), file, material, f"emit.{key}")
        if not 0.0 <= val <= 1.0:
            _fail(file, material, f"emit.{key}", f"expected 0 to 1, got {val}")
        unit_fields[key] = val
    return EmitRule(
        product=_req_name(raw, "product", file, material),
        direction=_parse_direction(raw.get("direction", "any"), file, material),
        rate_per_s=rate,
        need=_opt_name(raw, "need", file, material),
        need_below=_opt_name(raw, "need_below", file, material),
        temp_min=_opt_float(raw, "temp_min", file, material),
        temp_max=_opt_float(raw, "temp_max", file, material),
        **unit_fields,
    )


def _parse_emit(value: Any, file: str, material: str) -> tuple[EmitRule, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        _fail(file, material, "emit", f"expected a list of emit rules, got {value!r}")
    if len(value) > E_MAX:
        _fail(file, material, "emit", f"at most E_MAX={E_MAX} emit rules per material, got {len(value)}")
    return tuple(_parse_emit_rule(rule, file, material, i) for i, rule in enumerate(value))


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
