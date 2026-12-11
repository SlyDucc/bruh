"""Generate the compiled matter reference from the catalog.

The script compiles the catalog in
`src/evolutionary_neural_networks/matter/catalog` with `compile_catalog`
and writes `docs/reference/matter-materials.md`. Run it from the
repository root with `PYTHONPATH=src`:

    python scripts/gen_matter_reference.py

`render` returns the file text. `main` writes that text to `--out`,
or to the default path in this repository. Floats use six significant
figures. Material id -1 means no material. Infinite temperature
bounds stay as `inf` or `-inf`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.schema import (
    DIRECTION_BY_NAME,
    STATE_BY_NAME,
    UNSUPPORTED_BY_NAME,
)

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
DEFAULT_OUT = ROOT / "docs" / "reference" / "matter-materials.md"

STATE_BY_CODE = {code: name for name, code in STATE_BY_NAME.items()}
DIRECTION_BY_CODE = {code: name for name, code in DIRECTION_BY_NAME.items()}
UNSUPPORTED_BY_CODE = {code: name for name, code in UNSUPPORTED_BY_NAME.items()}

# (field, units or type, meaning) for the glossary table.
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


def _per_material(chem: Chemistry) -> dict[str, list[Any]]:
    data: dict[str, list[Any]] = {field: getattr(chem, field).tolist() for field in MATERIAL_FIELDS}
    data.update({field: getattr(chem, field).tolist() for field in INTO_FIELDS + BOOL_FIELDS})
    return data


def _materials_table(chem: Chemistry) -> list[str]:
    data = _per_material(chem)
    header = (
        ("id", "name", "state", "color")
        + ("density", "mass", "viscosity", "hardness", "span", "break_into", "unsupported")
        + ("start_temp", "conductivity", "heat_capacity", "transparency", "diffusivity")
        + ("temp_high", "high_into", "temp_low", "low_into")
        + ("flammability", "burn_ticks", "burn_into", "burn_heat")
        + ("conducts", "charged_into", "max_age", "age_into")
        + ("odor", "energy", "toxicity", "damage", "carryable", "empty", "spread_chance")
    )
    colors = chem.color.tolist()
    states = chem.state.tolist()
    spread = chem.spread_chance.tolist()
    unsupported = chem.unsupported.tolist()
    int_fields = ("span", "burn_ticks", "max_age")
    rows: list[tuple[str, ...]] = []
    for i, name in enumerate(chem.names):
        cells: dict[str, str] = {
            "id": str(i),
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
                    _float(temp_lo[i][slot]),
                    _float(temp_hi[i][slot]),
                )
            )
    return rows


def _transform_rows(chem: Chemistry) -> list[tuple[str, ...]]:
    data = _per_material(chem)
    rows: list[tuple[str, ...]] = []
    for i, name in enumerate(chem.names):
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


def render() -> str:
    """Return the matter reference text for the shipped catalog."""
    chem = compile_catalog(CATALOG_DIR)
    reactions = _reaction_rows(chem)
    emits = _emit_rows(chem)
    transforms = _transform_rows(chem)
    scalars = (
        ("tick_s", _float(chem.tick_s.tolist())),
        ("cell_size_m", _float(chem.cell_size_m.tolist())),
        ("heat_speedup", _float(chem.heat_speedup.tolist())),
        ("geo_temp", _float(chem.geo_temp.tolist())),
        ("sky_temp", _float(chem.sky_temp.tolist())),
    )
    lines: list[str] = [
        "---",
        "type: Reference",
        'title: "Matter materials: compiled catalog reference"',
        'description: "Lists every compiled material, reaction, emit rule, and transform from the matter catalog."',
        "status: active",
        "tags:",
        "  - matter",
        "  - catalog",
        "  - chemistry",
        "  - materials",
        "generated:",
        "  by: human+agent",
        '  at: "2026-12-11T00:00:00Z"',
        'stale_after: "2027-06-11"',
        "---",
        "",
        "# Matter materials: compiled catalog reference",
        "",
        "Do not edit this file by hand.",
        "Use `PYTHONPATH=src python scripts/gen_matter_reference.py` to regenerate this file.",
        "The generator reads the catalog with `compile_catalog` and writes this file.",
        "Numbers in this file come from the compiled catalog only.",
        "",
        f"This file lists {len(chem.names)} materials, {len(reactions)} listed reactions, "
        f"{len(emits)} emit rules, and {len(transforms)} transforms.",
        "",
        "## Materials",
        "",
        "The materials table lists one row per material id, in catalog order.",
        "Material id -1 means no product material.",
        "Infinite bounds show as `inf` or `-inf`.",
        "",
    ]
    lines.extend(_materials_table(chem))
    lines.extend(["", "## Field glossary", ""])
    lines.extend(
        _table(
            ("field", "units or type", "meaning"),
            [(f"`{field}`", units, meaning) for field, units, meaning in GLOSSARY],
        )
    )
    lines.extend(
        [
            "",
            "## Reactions",
            "",
            "Each row lists one compiled slot with chance greater than zero.",
            "The table omits mirror slots for two-way reactions.",
            "A slot with `mirror_ok` true is a mirror copy.",
            "`one_way` false marks a two-way listed reaction.",
            "Reaction slots carry no emit amounts.",
            "Emit rules live in the emit rules table.",
            "",
        ]
    )
    lines.extend(
        _table(
            (
                "a",
                "b",
                "slot",
                "prod_a",
                "prod_b",
                "chance",
                "temp_lo",
                "temp_hi",
                "charged_req",
                "burning_req",
                "one_way",
            ),
            reactions,
        )
    )
    lines.extend(["", "## Emit rules", "", "Each row lists one emit slot with a product material.", ""])
    lines.extend(
        _table(
            ("material", "slot", "product", "direction", "chance", "need", "temp_lo", "temp_hi"),
            emits,
        )
    )
    lines.extend(["", "## Transforms", "", "Each row lists one transform with a product material.", ""])
    lines.extend(_table(("material", "transform", "trigger", "into", "extra values"), transforms))
    lines.extend(["", "## Compile parameters", ""])
    lines.extend(_table(("parameter", "value"), scalars))
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Write the generated reference to `--out` and return 0."""
    parser = argparse.ArgumentParser(description="Generate the compiled matter reference.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output Markdown path")
    args = parser.parse_args(argv)
    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
