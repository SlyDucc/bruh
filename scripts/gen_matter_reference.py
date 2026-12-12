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
import importlib.util
from pathlib import Path
from typing import Any

from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog

try:
    import _matter_ref_tables as _tables
except ImportError:
    _path = Path(__file__).with_name("_matter_ref_tables.py")
    _spec = importlib.util.spec_from_file_location("_matter_ref_tables", _path)
    _tables = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_tables)

BOOL_FIELDS = _tables.BOOL_FIELDS
DIRECTION_BY_CODE = _tables.DIRECTION_BY_CODE
GLOSSARY = _tables.GLOSSARY
INTO_FIELDS = _tables.INTO_FIELDS
MATERIAL_FIELDS = _tables.MATERIAL_FIELDS
STATE_BY_CODE = _tables.STATE_BY_CODE
UNSUPPORTED_BY_CODE = _tables.UNSUPPORTED_BY_CODE
_bool = _tables._bool
_float = _tables._float
_name = _tables._name
_req = _tables._req
_table = _tables._table

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
DEFAULT_OUT = ROOT / "docs" / "reference" / "matter-materials.md"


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


def _temperature_transform_rows(chem: Chemistry, data, i: int, name: str) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    if int(data["high_into"][i]) >= 0:
        rows.append(
            (name, "temp_high", f"temp > {_float(data['temp_high'][i])}", _name(chem.names, data["high_into"][i]), "-")
        )
    if int(data["low_into"][i]) >= 0:
        rows.append(
            (name, "temp_low", f"temp < {_float(data['temp_low'][i])}", _name(chem.names, data["low_into"][i]), "-")
        )
    return rows


def _state_transform_rows(chem: Chemistry, data, i: int, name: str) -> list[tuple[str, ...]]:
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
    data = _per_material(chem)
    rows: list[tuple[str, ...]] = []
    for i, name in enumerate(chem.names):
        rows.extend(_temperature_transform_rows(chem, data, i, name))
        rows.extend(_state_transform_rows(chem, data, i, name))
    return rows


def _compile_scalars(chem: Chemistry) -> tuple[tuple[str, ...], ...]:
    return (
        ("tick_s", _float(chem.tick_s.tolist())),
        ("cell_size_m", _float(chem.cell_size_m.tolist())),
        ("heat_speedup", _float(chem.heat_speedup.tolist())),
        ("geo_temp", _float(chem.geo_temp.tolist())),
        ("sky_temp", _float(chem.sky_temp.tolist())),
    )


def _render_header(chem: Chemistry, reactions, emits, transforms) -> list[str]:
    return [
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


def _reactions_table(reactions) -> list[str]:
    return _table(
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


def render() -> str:
    """Return the matter reference text for the shipped catalog."""
    chem = compile_catalog(CATALOG_DIR)
    reactions = _reaction_rows(chem)
    emits = _emit_rows(chem)
    transforms = _transform_rows(chem)
    lines: list[str] = _render_header(chem, reactions, emits, transforms)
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
    lines.extend(_reactions_table(reactions))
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
    lines.extend(_table(("parameter", "value"), _compile_scalars(chem)))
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
