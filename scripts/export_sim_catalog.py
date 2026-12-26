"""Generate the C++ default catalog from the agent material definitions."""

import argparse
import os
import re
import textwrap
from pathlib import Path

import numpy as np

from sim.chemistry import compile_catalog


def literal(value):
    if value.dtype != np.float32:
        return str(int(value))
    if np.isposinf(value):
        return "kInfinity"
    if np.isneginf(value):
        return "-kInfinity"
    return str(value) + "f"


def render(chem, catalog):
    rows = [
        "// Default material catalog. The agent integration checks this table against its catalog inputs.",
        "constexpr std::string_view kNames[] = {",
        textwrap.indent(textwrap.fill(", ".join(f'"{s}"' for s in chem.names), width=116), "    "),
        "};",
        f"constexpr int kSlots = {chem.chance.shape[-1]};",
        f"constexpr int kEmits = {chem.emit_product.shape[-1]};",
        "struct CatalogData {",
    ]
    layout = (catalog / "tables.inc").read_text() + (catalog / "body_tables.inc").read_text()
    for dtype, name in re.findall(r"^SIM_(?:BODY_)?TABLE\((\w+), (\w+),", layout, re.MULTILINE):
        values = np.asarray(getattr(chem, name)).ravel()
        options, counts = np.unique(values, return_counts=True)
        default = options[counts.argmax()]
        edits = [f"{{{i}, {literal(v)}}}" for i, v in enumerate(values) if v != default]
        array = f"std::array<{dtype}, {values.size}> {name}"
        if len(edits) * 2 > values.size or values.size == 1:
            data = ", ".join(map(literal, values))
            line = f"{array} = {{{data}}};"
        else:
            cells = ", ".join(edits)
            line = f"{array} = table<{dtype}, {values.size}>({literal(default)}, {{{cells}}});"
        rows.extend(
            textwrap.wrap(line, width=120, initial_indent="  ", subsequent_indent="      ", break_on_hyphens=False)
        )
    return "\n".join([*rows, "};", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-root", type=Path, required=True, help="Path to a Sim checkout")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    catalog = args.sim_root / "src" / "catalog"
    target = catalog / "catalog.inc"
    output = render(compile_catalog(), catalog)
    if args.check:
        if output != target.read_text():
            raise SystemExit(f"Catalog is stale. Run python -m scripts.export_sim_catalog --sim-root {args.sim_root}")
    else:
        target.write_text(output)


if __name__ == "__main__":
    main()
