"""Import-layer test for the matter package (ADR 0012, section 9, and ADR 0030).

Layers: 1 catalog/schema/chemistry, 2 cells, 3 passes and fluids, 4 step,
5 agents, 6 world, 7 render/health/scripted. The passes are in `physics/`,
`biology/`, `signals/`, and `chemistry/` (`react` and `fire` only). A name in
the layer mapping covers a module file and a package directory, and the
longest name wins. A module may import its own layer and earlier layers,
never a later layer. Passes never import other passes or `fluids`; the
modules of one pass package may import each other. In `fluids/`, only
`flow` imports a pass, and only `move`. Layer 1 modules import no project
module from a later layer and no other project package. Imports inside
layer 1 (`chemistry` importing `schema`) are allowed. The `brains` package
counts as layer 5, so layer 6 (`world`) may import it.
"""

import ast
import importlib
from pathlib import Path

import matter_physics
import pytest

ROOT = Path(__file__).resolve().parents[3]
MATTER_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter"
PACKAGE = "evolutionary_neural_networks.matter"
PHYSICS = Path(matter_physics.__path__[0])
LAYER_BY_STEM = {
    "catalog": 1,
    "schema": 1,
    "chemistry": 1,
    "cells": 2,
    "cuda": 2,
    "physics": 3,
    "chemistry.react": 3,
    "chemistry.fire": 3,
    "biology": 3,
    "signals": 3,
    "fluids": 3,
    "native": 3,
    "passes": 3,
    "step": 4,
    "flow": 4,
    "agents": 5,
    "world": 6,
    "render": 7,
    "health": 7,
    "scripted": 7,
    "sandbox": 7,
}
SUBJECTS = {"physics", "biology", "signals"}
CHEMISTRY_PASSES = {"chemistry.react", "chemistry.fire"}
# Old `matter.passes` path to its new module (ADR 0030, rule 8).
OLD_PATHS = {
    "charge": "physics.charge",
    "fields": "signals.fields",
    "fire": "chemistry.fire",
    "heat": "physics.heat",
    "moisture": "physics.moisture",
    "pressure": "fluids.pressure",
    "react": "chemistry.react",
    "support": "physics.support",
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
    if module == PACKAGE:
        return 1
    if module.startswith(PACKAGE + "."):
        return layer_in_matter(module[len(PACKAGE) + 1 :]) or 99
    if module == "evolutionary_neural_networks.brains" or module.startswith("evolutionary_neural_networks.brains."):
        return 5
    if module.startswith("evolutionary_neural_networks"):
        return 99
    return None


def pass_of(module: str) -> str | None:
    """Return the pass that a module belongs to, such as `physics.move`, or None."""
    name = ".".join(module.removeprefix(PACKAGE + ".").split(".")[:2])
    if name in CHEMISTRY_PASSES or ("." in name and name.split(".")[0] in SUBJECTS):
        return name
    return None


def _layer_name(name: str) -> str:
    """Resolve imports from either package against the original layer map."""
    if name == "matter_physics":
        return PACKAGE
    if name.startswith("matter_physics."):
        return PACKAGE + name.removeprefix("matter_physics")
    return name


def is_module(name: str) -> bool:
    """Return whether a dotted name is a module file or package of matter."""
    name = _layer_name(name)
    if not name.startswith(PACKAGE + "."):
        return False
    rel = Path(*name[len(PACKAGE) + 1 :].split("."))
    return any(
        (root / rel.with_suffix(".py")).is_file() or (root / rel / "__init__.py").is_file()
        for root in (MATTER_DIR, PHYSICS)
    )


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
    return [_layer_name(name) for name in found]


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
    own_layer, own_pass = layer_of(path), pass_of(own)
    in_fluids = own.startswith(PACKAGE + ".fluids")
    errors: list[str] = []
    for module in imports_of(path, source):
        layer, other_pass = layer_of_import(module), pass_of(module)
        if layer is None:
            continue
        if layer > own_layer:
            errors.append(f"{own} (layer {own_layer}) imports {module} (layer {layer})")
        if own_pass and other_pass not in (None, own_pass):
            errors.append(f"pass {own} imports another pass: {module}")
        if own_pass and module.startswith((PACKAGE + ".fluids", PACKAGE + ".passes")):
            errors.append(f"pass {own} imports {module}")
        if (own_pass or in_fluids) and module.removeprefix(PACKAGE + ".") in SUBJECTS:
            errors.append(f"{own} imports a whole subject folder, which can hide a pass: {module}")
        if in_fluids and other_pass and (own, other_pass) != (PACKAGE + ".fluids.flow", "physics.move"):
            errors.append(f"fluid module {own} imports a pass: {module}")
    return errors


def test_no_module_imports_a_later_layer() -> None:
    modules = sorted(MATTER_DIR.rglob("*.py"))
    assert {"__init__.py", "bodies.py", "rollout.py"} <= {path.name for path in modules}
    assert [error for path in modules for error in import_errors(path)] == []


@pytest.mark.parametrize(
    ("file", "source"),
    [
        ("cells.py", "from .chemistry import react"),
        ("cells.py", "from matter_physics.chemistry import react"),
        ("chemistry/__init__.py", "from . import fire"),
        ("chemistry/tables.py", "from ..cells import Cells"),
        ("physics/heat.py", "from .move import move_pass"),
        ("physics/heat.py", "from . import move"),
        ("physics/heat.py", "from ..chemistry.fire import fire_pass"),
        ("physics/heat.py", "from ..biology import life"),
        ("physics/heat.py", "from ..fluids import gas_diffusion_pass"),
        ("physics/heat.py", "from ..passes import move"),
        ("physics/heat.py", "from .. import biology"),
        ("physics/heat.py", "from ..biology import life_pass"),
        ("physics/heat.py", "from . import move_pass"),
        ("biology/life/emit.py", "from ...signals.fields import fields_pass"),
        ("fluids/flow.py", "from ..physics.heat import heat_pass"),
        ("fluids/flow.py", "from ..physics import heat_pass"),
        ("fluids/pipe.py", "from ..physics.move import move_pass"),
    ],
)
def test_forbidden_import_is_found(file: str, source: str) -> None:
    assert import_errors(MATTER_DIR / file, source)


@pytest.mark.parametrize(
    ("file", "source"),
    [
        ("chemistry/react.py", "from ..cells import Cells"),
        ("chemistry/react.py", "from .tables import Chemistry"),
        ("biology/life/emit.py", "from .plan import emit_plan"),
        ("fluids/flow.py", "from ..physics.move import move_pass"),
    ],
)
def test_allowed_import_passes(file: str, source: str) -> None:
    """The check accepts imports that ADR 0030 allows."""
    assert import_errors(MATTER_DIR / file, source) == []


def test_old_pass_paths_reach_the_new_modules() -> None:
    for old, new in OLD_PATHS.items():
        assert importlib.import_module(f"{PACKAGE}.passes.{old}") is importlib.import_module(f"{PACKAGE}.{new}")
    for old, new in {"life": "biology.life", "fluid": "fluids", "move": "physics.move"}.items():
        module, package = (importlib.import_module(f"{PACKAGE}.{name}") for name in (f"passes.{old}", new))
        assert module.__all__ == package.__all__
        for name in package.__all__:
            assert getattr(module, name) is getattr(package, name)


@pytest.mark.parametrize("path", ["life.emit", "fluid.pipe", "move.cuda"])
def test_old_pass_paths_stop_at_the_pass(path: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"{PACKAGE}.passes.{path}")


def test_physics_imports_share_one_module() -> None:
    """Every previous import resolves to the installed module, including nested passes and CUDA registration."""
    assert importlib.import_module(f"{PACKAGE}.catalog") is importlib.import_module("matter_physics.catalog")
    for path in PHYSICS.rglob("*.py"):
        parts = list(path.relative_to(PHYSICS).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        if parts:
            name = ".".join(parts)
            assert importlib.import_module(f"{PACKAGE}.{name}") is importlib.import_module(f"matter_physics.{name}")
            assert not (MATTER_DIR / path.relative_to(PHYSICS)).exists()


def test_layer_one_modules_exist() -> None:
    assert (PHYSICS / "schema" / "__init__.py").is_file()
    assert (PHYSICS / "schema" / "base.py").is_file()
    assert (PHYSICS / "schema" / "materials.py").is_file()
    assert (PHYSICS / "schema" / "reactions.py").is_file()
    assert (PHYSICS / "chemistry" / "__init__.py").is_file()
    assert (PHYSICS / "catalog").is_dir()
    assert LAYER_BY_STEM["sandbox"] == 7
    assert (MATTER_DIR / "sandbox" / "__init__.py").is_file()


def test_no_import_cycle_in_matter() -> None:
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
