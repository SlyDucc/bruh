"""Contract tests for the generated CLI reference and package map documents.

One test lists tracked source packages with `git ls-files`, so this file needs a git checkout.
"""

import importlib.util
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.xdist_group("passes")

ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = ROOT / "scripts" / "gen_project_reference.py"
CLI_REFERENCE_PATH = ROOT / "docs" / "reference" / "cli-reference.md"
PACKAGE_MAP_PATH = ROOT / "docs" / "reference" / "package-map.md"
PACKAGE_PREFIX = "src/evolutionary_neural_networks"


def _load_generator():
    """Load the generator module from its file path."""
    spec = importlib.util.spec_from_file_location("gen_project_reference", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_cli_reference_is_current() -> None:
    """The committed CLI reference matches a fresh render byte for byte."""
    generator = _load_generator()
    rendered = generator.render_cli_reference()
    assert CLI_REFERENCE_PATH.read_bytes() == rendered.encode("utf-8")
    for module in ("evolutionary_neural_networks.viewer.matter",):
        assert module in rendered, module


def _tracked_top_level_packages() -> list[str]:
    """Return the top-level package names under the source package from tracked files."""
    proc = subprocess.run(
        ["git", "ls-files", "--", PACKAGE_PREFIX],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    packages = set()
    for line in proc.stdout.splitlines():
        parts = line.strip().split("/")
        if len(parts) > 3:
            packages.add(parts[2])
    return sorted(packages)


def test_generated_package_map_is_current_and_complete() -> None:
    """The committed package map matches a fresh render and lists each top-level package."""
    generator = _load_generator()
    rendered = generator.render_package_map()
    assert PACKAGE_MAP_PATH.read_bytes() == rendered.encode("utf-8")
    for name in _tracked_top_level_packages():
        assert f"{PACKAGE_PREFIX}/{name}" in rendered, name


def test_generator_cli_check_mode_exits_zero() -> None:
    """The generator `--check` mode returns exit code zero in-process (brief 372 section 4).

    Runs `generator.main(["--check"])` instead of a subprocess: the two
    byte-compare tests above already render both documents in-process.
    Tradeoff: a subprocess also proves a fresh interpreter with a clean
    environment can run the script; that path stays covered by the PR
    gate `scripts/gen_project_reference.py --check` itself.
    """
    generator = _load_generator()
    assert generator.main(["--check"]) == 0
