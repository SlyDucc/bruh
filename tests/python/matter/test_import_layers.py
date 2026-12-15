"""Import-layer test for the matter package (ADR 0012, section 9).

Layers: 1 catalog/schema/chemistry, 2 cells, 3 passes, 4 step,
5 bodies/actions/senses, 6 world, 7 render/health/scripted. A module
may import its own layer and earlier layers, never a later layer.
Passes never import other passes. Layer 1 modules import no project
module from a later layer and no other project package. Imports
inside layer 1 (`chemistry` importing `schema`) are allowed, because
both modules are in layer 1. The `brains` package counts as layer 5,
so layer 6 (`world`) may import it. Future slices need no edit here:
the mapping below already covers every module named in the ADR.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MATTER_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter"
PACKAGE = "evolutionary_neural_networks.matter"
LAYER_BY_STEM = {
    "chemistry": 1,
    "cells": 2,
    "step": 4,
    "flow": 4,
    "world": 6,
    "render": 7,
    "health": 7,
    "scripted": 7,
    "sandbox": 7,
}


def layer_of(path: Path) -> int:
    """Return the ADR layer of a matter module by directory and name."""
    rel = path.relative_to(MATTER_DIR)
    if rel.parts[0] == "passes":
        return 3
    if rel.parts[0] == "catalog":
        return 1
    if rel.parts[0] == "schema":
        return 1
    if rel.parts[0] == "agents":
        return 5
    if rel.parts[0] in ("sandbox", "scripted"):
        return 7
    if path.name == "__init__.py":
        if len(rel.parts) == 1:
            return 1
    elif path.stem in LAYER_BY_STEM:
        return LAYER_BY_STEM[path.stem]
    raise AssertionError(f"unmapped matter module {rel}, add it to the layer mapping in this test")


def layer_of_import(module: str) -> int | None:
    """Return the layer of an imported module, or None for external code."""
    if module == PACKAGE or module.startswith(PACKAGE + "."):
        rest = module[len(PACKAGE) :].strip(".")
        if not rest:
            return 1
        first = rest.split(".")[0]
        if first == "passes":
            return 3
        if first == "catalog":
            return 1
        if first == "schema":
            return 1
        if first == "agents":
            return 5
        if first in ("sandbox", "scripted"):
            return 7
        return LAYER_BY_STEM.get(first, 99)
    if module == "evolutionary_neural_networks.brains" or module.startswith("evolutionary_neural_networks.brains."):
        return 5
    if module.startswith("evolutionary_neural_networks"):
        return 99
    return None


def imports_of(path: Path) -> list[str]:
    """Return absolute module names imported by one Python file."""
    rel = path.relative_to(MATTER_DIR)
    package_parts = ["evolutionary_neural_networks", "matter"]
    if str(rel.parent) != ".":
        package_parts += list(rel.parent.parts)
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package_parts[: len(package_parts) - (node.level - 1)]
                if node.module:
                    found.append(".".join(base + node.module.split(".")))
                else:
                    found += [".".join(base + [alias.name]) for alias in node.names]
            elif node.module:
                found.append(node.module)
    return found


def dotted_name(path: Path) -> str:
    """Return the dotted module name for a matter file."""
    rel = path.relative_to(MATTER_DIR)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return PACKAGE + ("." + ".".join(parts) if parts else "")


def test_no_module_imports_a_later_layer() -> None:
    """Every matter module imports only its own layer and earlier layers."""
    modules = sorted(MATTER_DIR.rglob("*.py"))
    names = {path.name for path in modules}
    assert {"__init__.py", "materials.py", "chemistry.py"} <= names
    for path in modules:
        rel = path.relative_to(MATTER_DIR)
        own_layer = layer_of(path)
        for module in imports_of(path):
            imported_layer = layer_of_import(module)
            if imported_layer is None:
                continue
            assert imported_layer <= own_layer, f"{rel} (layer {own_layer}) imports {module} (layer {imported_layer})"
            if own_layer == 1:
                assert imported_layer == 1, f"layer 1 module {rel} imports {module}"
            if rel.parts[0] == "passes" and module.startswith(PACKAGE + ".passes"):
                assert module == dotted_name(path), f"pass {rel} imports another pass: {module}"


def test_layer_one_modules_exist() -> None:
    """Layer 1 has the schema and chemistry modules from slice 1."""
    assert (MATTER_DIR / "schema" / "__init__.py").is_file()
    assert (MATTER_DIR / "schema" / "base.py").is_file()
    assert (MATTER_DIR / "schema" / "materials.py").is_file()
    assert (MATTER_DIR / "schema" / "reactions.py").is_file()
    assert (MATTER_DIR / "chemistry.py").is_file()
    assert (MATTER_DIR / "catalog").is_dir()
    assert LAYER_BY_STEM["sandbox"] == 7
    assert (MATTER_DIR / "sandbox" / "__init__.py").is_file()


def test_no_import_cycle_in_matter() -> None:
    """The matter package import graph has no cycle."""
    modules = sorted(MATTER_DIR.rglob("*.py"))
    names = {dotted_name(path) for path in modules}
    graph: dict[str, set[str]] = {}
    for path in modules:
        deps: set[str] = set()
        for module in imports_of(path):
            matches = [name for name in names if module == name or module.startswith(name + ".")]
            if matches:
                deps.add(max(matches, key=len))
        graph[dotted_name(path)] = deps
    state: dict[str, int] = {}

    def visit(node: str, trail: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(graph.get(node, set())):
            if state.get(nxt) == 1:
                cycle = trail[trail.index(nxt) :] + [nxt]
                raise AssertionError(f"import cycle in matter: {' -> '.join(cycle)}")
            if nxt not in state:
                visit(nxt, trail + [nxt])
        state[node] = 2

    for node in sorted(graph):
        if node not in state:
            visit(node, [node])
