"""Check package imports in experiment and script sources, including imports inside functions."""

import ast
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PACKAGE = "evolutionary_neural_networks"


def _package_imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(PACKAGE):
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.startswith(PACKAGE))
    return found


def _resolves(module: str) -> bool:
    parts = module.split(".")
    path = REPO / "src" / Path(*parts)
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def test_experiment_and_script_imports_resolve() -> None:
    missing = []
    for root in ("experiments", "scripts"):
        for path in sorted((REPO / root).rglob("*.py")):
            if path.is_relative_to(REPO / "experiments" / "results"):
                # Saved experiments can include source snapshots from older revisions.
                continue
            missing += [f"{path.relative_to(REPO)}: {m}" for m in _package_imports(path) if not _resolves(m)]
    assert not missing, "stale imports:\n" + "\n".join(missing)


def test_package_is_importable() -> None:
    assert importlib.util.find_spec(PACKAGE) is not None
