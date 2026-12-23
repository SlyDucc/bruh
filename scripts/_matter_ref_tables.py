"""Markdown table formatters and compiled-catalog row builders for the matter reference."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.schema.base import (
    DIRECTION_BY_NAME,
    STATE_BY_NAME,
    UNSUPPORTED_BY_NAME,
)

STATE_BY_CODE = {code: name for name, code in STATE_BY_NAME.items()}
DIRECTION_BY_CODE = {code: name for name, code in DIRECTION_BY_NAME.items()}
UNSUPPORTED_BY_CODE = {code: name for name, code in UNSUPPORTED_BY_NAME.items()}

MATERIAL_FIELDS: tuple[str, ...] = (
    "density",
    "mass",
    "viscosity",
    "hardness",
    "dig_steps",
    "dig_cost",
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
    "water_capacity",
    "water_wicking",
    "evap_rate",
)

INTO_FIELDS: tuple[str, ...] = ("break_into", "high_into", "low_into", "burn_into", "charged_into", "age_into")

BOOL_FIELDS: tuple[str, ...] = ("conducts", "carryable", "empty", "edible", "submerges", "water_source")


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


def _table(header: tuple[str, ...], rows: Iterable[tuple[str, ...]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " :--- |" * len(header)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _per_material(chem: Chemistry) -> dict[str, list[Any]]:
    data: dict[str, list[Any]] = {field: getattr(chem, field).tolist() for field in MATERIAL_FIELDS}
    data.update({field: getattr(chem, field).tolist() for field in INTO_FIELDS + BOOL_FIELDS})
    return data


def _materials_table(chem: Chemistry) -> list[str]:
    data = _per_material(chem)
    header = (
        ("id", "name", "state", "color")
        + ("density", "mass", "viscosity", "hardness", "span", "break_into", "unsupported")
        + ("dig_steps", "dig_energy", "dig_cost", "edible", "submerges")
        + ("start_temp", "conductivity", "heat_capacity", "transparency", "diffusivity")
        + ("temp_high", "high_into", "temp_low", "low_into")
        + ("flammability", "burn_ticks", "burn_into", "burn_heat")
        + ("conducts", "charged_into", "max_age", "age_into")
        + ("odor", "energy", "toxicity", "damage", "carryable", "empty", "spread_chance")
        + ("water_capacity", "water_wicking", "water_source", "evap_rate")
    )
    colors = chem.color.tolist()
    states = chem.state.tolist()
    spread = chem.spread_chance.tolist()
    unsupported = chem.unsupported.tolist()
    int_fields = ("dig_steps", "span", "burn_ticks", "max_age")
    rows: list[tuple[str, ...]] = []
    for i, name in enumerate(chem.names):
        cells: dict[str, str] = {
            "id": str(i),
            "dig_energy": _float(data["dig_steps"][i] * data["dig_cost"][i]),
            "name": name,
            "state": f"{STATE_BY_CODE[int(states[i])]} ({int(states[i])})",
            "color": ", ".join(str(int(part)) for part in colors[i]),
            "spread_chance": _float(spread[i]),
            "unsupported": UNSUPPORTED_BY_CODE[int(unsupported[i])],
        }
        for field in MATERIAL_FIELDS:
            cells[field] = str(int(data[field][i])) if field in int_fields else _float(data[field][i])
        for field in INTO_FIELDS:
            cells[field] = _name(chem.names, data[field][i])
        for field in BOOL_FIELDS:
            cells[field] = _bool(data[field][i])
        rows.append(tuple(cells[field] for field in header))
    return _table(header, rows)


def _reaction_rows(chem: Chemistry) -> list[tuple[str, ...]]:
    chance = chem.chance.tolist()
    prod_a = chem.prod_a.tolist()
    prod_b = chem.prod_b.tolist()
    temp_lo = chem.temp_lo.tolist()
    temp_hi = chem.temp_hi.tolist()
    charged_req = chem.charged_req.tolist()
    burning_req = chem.burning_req.tolist()
    one_way = chem.one_way.tolist()
    mirror_ok = chem.mirror_ok.tolist()
    rows: list[tuple[str, ...]] = []
    for a, name_a in enumerate(chem.names):
        for b, name_b in enumerate(chem.names):
            for slot in range(len(chance[a][b])):
                if float(chance[a][b][slot]) <= 0.0 or (a != b and bool(mirror_ok[a][b][slot])):
                    continue
                rows.append(
                    (
                        name_a,
                        name_b,
                        str(slot),
                        _name(chem.names, prod_a[a][b][slot]),
                        _name(chem.names, prod_b[a][b][slot]),
                        _float(chance[a][b][slot]),
                        _float(temp_lo[a][b][slot]),
                        _float(temp_hi[a][b][slot]),
                        _req(charged_req[a][b][slot]),
                        _req(burning_req[a][b][slot]),
                        _bool(one_way[a][b][slot]),
                    )
                )
    return rows


def _emit_rows(chem: Chemistry) -> list[tuple[str, ...]]:
    product = chem.emit_product.tolist()
    direction = chem.emit_dir.tolist()
    chance = chem.emit_chance.tolist()
    need = chem.emit_need.tolist()
    need_below = chem.emit_need_below.tolist()
    min_light = chem.emit_min_light.tolist()
    need_moist = chem.emit_need_moisture_below.tolist()
    consume_moist = chem.emit_consume_moisture_below.tolist()
    temp_lo = chem.emit_temp_lo.tolist()
    temp_hi = chem.emit_temp_hi.tolist()
    rows: list[tuple[str, ...]] = []
    for i, name in enumerate(chem.names):
        for slot in range(len(product[i])):
            if int(product[i][slot]) < 0:
                continue
            rows.append(
                (
                    name,
                    str(slot),
                    _name(chem.names, product[i][slot]),
                    DIRECTION_BY_CODE[int(direction[i][slot])],
                    _float(chance[i][slot]),
                    _name(chem.names, need[i][slot]),
                    _name(chem.names, need_below[i][slot]),
                    _float(min_light[i][slot]),
                    _float(need_moist[i][slot]),
                    _float(consume_moist[i][slot]),
                    _float(temp_lo[i][slot]),
                    _float(temp_hi[i][slot]),
                )
            )
    return rows


def _transform_temp_rows(name, i, data, chem) -> list[tuple[str, ...]]:
    """Return temp_high and temp_low transform rows for one material."""
    rows: list[tuple[str, ...]] = []
    if int(data["high_into"][i]) >= 0:
        rows.append(
            (
                name,
                "temp_high",
                f"temp > {_float(data['temp_high'][i])}",
                _name(chem.names, data["high_into"][i]),
                "-",
            )
        )
    if int(data["low_into"][i]) >= 0:
        rows.append(
            (name, "temp_low", f"temp < {_float(data['temp_low'][i])}", _name(chem.names, data["low_into"][i]), "-")
        )
    return rows


def _transform_charge_burn_rows(name, i, data, chem) -> list[tuple[str, ...]]:
    """Return charged and burn transform rows for one material."""
    rows: list[tuple[str, ...]] = []
    if int(data["charged_into"][i]) >= 0:
        rows.append(
            (
                name,
                "charged",
                "charge != 0",
                _name(chem.names, data["charged_into"][i]),
                f"conducts {_bool(data['conducts'][i])}",
            )
        )
    if int(data["burn_into"][i]) >= 0:
        rows.append(
            (
                name,
                "burn",
                "burn counter reaches 0",
                _name(chem.names, data["burn_into"][i]),
                f"flammability {_float(data['flammability'][i])} per tick; "
                f"burn_ticks {int(data['burn_ticks'][i])}; "
                f"burn_heat {_float(data['burn_heat'][i])} degrees per second",
            )
        )
    return rows


def _transform_break_age_rows(name, i, data, chem) -> list[tuple[str, ...]]:
    """Return break and age transform rows for one material."""
    rows: list[tuple[str, ...]] = []
    if int(data["break_into"][i]) >= 0:
        rows.append(
            (
                name,
                "break",
                f"support distance > span {int(data['span'][i])}",
                _name(chem.names, data["break_into"][i]),
                f"span {int(data['span'][i])}",
            )
        )
    if int(data["age_into"][i]) >= 0:
        rows.append(
            (
                name,
                "age",
                f"age >= max_age {int(data['max_age'][i])}",
                _name(chem.names, data["age_into"][i]),
                f"max_age {int(data['max_age'][i])}",
            )
        )
    return rows


def _transform_rows(chem: Chemistry) -> list[tuple[str, ...]]:
    """Return every transform row, in high, low, charged, burn, break, age order per material."""
    data = _per_material(chem)
    rows: list[tuple[str, ...]] = []
    for i, name in enumerate(chem.names):
        rows.extend(_transform_temp_rows(name, i, data, chem))
        rows.extend(_transform_charge_burn_rows(name, i, data, chem))
        rows.extend(_transform_break_age_rows(name, i, data, chem))
    return rows
