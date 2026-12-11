"""Shared constants and field helpers for the catalog schema (ADR 0012).

The caps, the state and direction values, `CatalogError`, and the
small field helpers live here. Both `schema` and `schema_reactions`
import them from this module, so neither module imports the other
for shared names. This module is layer 1 and imports no project
module.
"""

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
UNSUPPORTED_FALL = 0
UNSUPPORTED_BREAK = 1
UNSUPPORTED_BY_NAME: dict[str, int] = {"fall": UNSUPPORTED_FALL, "break": UNSUPPORTED_BREAK}


class CatalogError(ValueError):
    """Raised when a catalog file fails schema validation."""


def _fail(file: str, material: str, field_name: str, detail: str) -> NoReturn:
    """Raise a CatalogError that names the file, material, and field."""
    raise CatalogError(f"{file}: material '{material}': field '{field_name}': {detail}")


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
