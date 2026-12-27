"""Check imports across the material catalog, Sim client and world layers (ADRs 0012 and 0016)."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MATTER_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter"
PACKAGE = "evolutionary_neural_networks.matter"
LAYER_BY_STEM = {
    "chemistry": 1,
    "fields": 1,
    "cells": 2,
    "agents": 2,
    "_buffers": 2,
    "native": 2,
    "step": 4,
    "flow": 4,
    "world": 6,
    "render": 7,
    "health": 7,
    "scripted": 7,
    "sandbox": 7,
}


def layer_in_matter(name: str) -> int | None:
    """Return the layer of a dotted name inside matter, from its longest mapped prefix."""
    parts = name.split(".")
    for size in range(len(parts), 0, -1):
        layer = LAYER_BY_STEM.get(".".join(parts[:size]))
        if layer is not None:
            return layer
    return None


def layer_of(path: Path) -> int:
    """Return the ADR layer of a matter module by directory and name."""
    name = dotted_name(path)[len(PACKAGE) :].strip(".")
    layer = layer_in_matter(name) if name else 1
    assert layer is not None, f"unmapped matter module {name}, add it to the layer mapping in this test"
    return layer


def layer_of_import(module: str) -> int | None:
    """Return the layer of an imported module, or None for external code."""
    if module in (
        "evolutionary_neural_networks",
        "evolutionary_neural_networks.tensors",
        "evolutionary_neural_networks.randomness",
        "evolutionary_neural_networks._native",
    ):
        return 0
    if module == PACKAGE:
        return 1
    if module.startswith(PACKAGE + "."):
        return layer_in_matter(module[len(PACKAGE) + 1 :]) or 99
    if module == "evolutionary_neural_networks.brains" or module.startswith("evolutionary_neural_networks.brains."):
        return 5
    if module.startswith("evolutionary_neural_networks"):
        return 99
    return None


def is_module(name: str) -> bool:
    if not name.startswith(PACKAGE + "."):
        return False
    path = MATTER_DIR.joinpath(*name[len(PACKAGE) + 1 :].split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def imports_of(path: Path, source: str | None = None) -> list[str]:
    """Return absolute module names imported by one Python file, with the submodules that `from` imports name."""
    rel = path.relative_to(MATTER_DIR)
    package_parts = ["evolutionary_neural_networks", "matter", *rel.parent.parts]
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text() if source is None else source)):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package_parts[: len(package_parts) - (node.level - 1)] if node.level else []
            module = ".".join(base + (node.module.split(".") if node.module else []))
            names = [f"{module}.{alias.name}" for alias in node.names]
            if node.module:
                found.append(module)
                names = [name for name in names if is_module(name)]
            found += names
    return found


def dotted_name(path: Path) -> str:
    """Return the dotted module name for a matter file."""
    rel = path.relative_to(MATTER_DIR)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return PACKAGE + ("." + ".".join(parts) if parts else "")


def import_errors(path: Path, source: str | None = None) -> list[str]:
    """Return the import rules that one matter module breaks."""
    own = dotted_name(path)
    errors = []
    for module in imports_of(path, source):
        layer = layer_of_import(module)
        if layer is not None and layer > layer_of(path):
            errors.append(f"{own} imports {module} from a later layer")
    return errors


def test_no_module_imports_a_later_layer() -> None:
    modules = sorted(MATTER_DIR.rglob("*.py"))
    assert {"__init__.py", "bodies.py", "rollout.py"} <= {path.name for path in modules}
    assert [error for path in modules for error in import_errors(path)] == []


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("chemistry.py", "from .cells import Cells"),
        ("cells.py", "from . import step"),
        ("agents/senses.py", "from ..world import state"),
        ("_buffers.py", "from evolutionary_neural_networks.brains.io import BrainObs"),
        ("world/state.py", "from .. import render"),
        ("world/state.py", "import evolutionary_neural_networks.viewer"),
    ],
)
def test_later_layer_imports_fail(path, source):
    assert import_errors(MATTER_DIR / path, source)


def test_shared_tensor_helpers_are_available_to_all_layers():
    assert not import_errors(
        MATTER_DIR / "chemistry.py", "from evolutionary_neural_networks.tensors import TensorRecord"
    )
