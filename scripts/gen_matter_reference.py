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
import sys
from pathlib import Path

from evolutionary_neural_networks.matter.chemistry import compile_catalog

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "reference" / "matter-materials.md"


def _load_helper(name: str):
    """Load one helper module from the scripts folder beside this file."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


try:
    import _matter_ref_tables as _tables
except ImportError:
    _tables = _load_helper("_matter_ref_tables")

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
    ("dig_steps", "actions per cell", "Number of successful dig actions to break a cell."),
    ("dig_energy", "energy per cell", "Total energy for all dig actions on a cell."),
    ("dig_cost", "energy per action", "The compiler divides dig_energy by dig_steps."),
    ("edible", "true or false", "Agents can eat this material. Toxic food can cause harm."),
    ("submerges", "true or false", "The agent uses oxygen when this material covers its body and airway."),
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
        "Health an agent loses when it eats this material.",
    ),
    ("damage", "catalog value, no unit in the schema", "Contact harm from a cell of this material."),
    ("carryable", "true or false", "Pickup action can carry cells of this material."),
    ("water_capacity", "fraction, 0 to 1", "Maximum moisture fraction this material can store."),
    ("water_wicking", "dimensionless conductance", "Capillary moisture diffusion rate between porous neighbors."),
    ("water_source", "true or false", "Marks liquid water sources that wet adjacent porous cells."),
    ("evap_rate", "fraction per tick", "Surface drying step per moisture pass next to empty gas."),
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
    (
        "emit_need_below",
        "material name or none (-1)",
        "Material needed under the source cell (-y).",
    ),
    ("emit_min_light", "fraction, 0 to 1", "Minimum cell light needed for the emit rule to fire."),
    (
        "emit_need_moisture_below",
        "fraction, 0 to 1",
        "Minimum moisture fraction needed in the cell directly under the source (-y).",
    ),
    (
        "emit_consume_moisture_below",
        "fraction, 0 to 1",
        "Moisture fraction drawn from the cell directly under the source (-y) when the emit fires.",
    ),
    ("emit_temp_lo", "degrees Celsius or -inf", "Emit rule needs cell temperature at this bound or higher."),
    ("emit_temp_hi", "degrees Celsius or inf", "Emit rule needs cell temperature at this bound or lower."),
    ("tick_s", "seconds per tick", "Compile tick length for rate to chance conversion."),
    ("cell_size_m", "meters per cell", "Compile cell size."),
    ("heat_speedup", "dimensionless factor", "Heat diffusion speed factor for the heat pass."),
    ("geo_temp", "degrees Celsius", "Geothermal source temperature for the heat pass."),
    ("sky_temp", "degrees Celsius", "Sky source temperature for the heat pass."),
)


def _front_matter(chem, reactions, emits, transforms) -> list[str]:
    """Return the header lines up to the materials table."""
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
        '  at: "2026-12-15T00:00:00Z"',
        'stale_after: "2027-06-15"',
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
    return lines


def _glossary_lines() -> list[str]:
    """Return the field glossary section lines."""
    lines: list[str] = ["", "## Field glossary", ""]
    lines.extend(
        _tables._table(
            ("field", "units or type", "meaning"),
            [(f"`{field}`", units, meaning) for field, units, meaning in GLOSSARY],
        )
    )
    return lines


def _reactions_lines(reactions: list[tuple[str, ...]]) -> list[str]:
    """Return the reactions section lines."""
    lines: list[str] = [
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
    lines.extend(
        _tables._table(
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
    return lines


def _emits_lines(emits: list[tuple[str, ...]]) -> list[str]:
    """Return the emit rules section lines."""
    lines: list[str] = ["", "## Emit rules", "", "Each row lists one emit slot with a product material.", ""]
    lines.extend(
        _tables._table(
            (
                "material",
                "slot",
                "product",
                "direction",
                "chance",
                "need",
                "need_below",
                "min_light",
                "need_moisture_below",
                "consume_moisture_below",
                "temp_lo",
                "temp_hi",
            ),
            emits,
        )
    )
    return lines


def _transforms_lines(transforms: list[tuple[str, ...]]) -> list[str]:
    """Return the transforms section lines."""
    lines: list[str] = ["", "## Transforms", "", "Each row lists one transform with a product material.", ""]
    lines.extend(_tables._table(("material", "transform", "trigger", "into", "extra values"), transforms))
    return lines


def _scalars_table(chem) -> list[str]:
    """Return the compile parameters table lines."""
    scalars = (
        ("tick_s", _tables._float(chem.tick_s.tolist())),
        ("cell_size_m", _tables._float(chem.cell_size_m.tolist())),
        ("heat_speedup", _tables._float(chem.heat_speedup.tolist())),
        ("geo_temp", _tables._float(chem.geo_temp.tolist())),
        ("sky_temp", _tables._float(chem.sky_temp.tolist())),
    )
    return _tables._table(("parameter", "value"), scalars)


def render() -> str:
    """Return the matter reference text for the shipped catalog."""
    chem = compile_catalog()
    reactions = _tables._reaction_rows(chem)
    emits = _tables._emit_rows(chem)
    transforms = _tables._transform_rows(chem)
    lines = _front_matter(chem, reactions, emits, transforms)
    lines.extend(_tables._materials_table(chem))
    lines.extend(_glossary_lines())
    lines.extend(_reactions_lines(reactions))
    lines.extend(_emits_lines(emits))
    lines.extend(_transforms_lines(transforms))
    lines.extend(["", "## Compile parameters", ""])
    lines.extend(_scalars_table(chem))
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
