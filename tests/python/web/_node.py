"""Run a script against the browser modules in Node, from a copy of the web folder that Node reads as ES modules."""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

WEB = Path(evolutionary_neural_networks.__file__).parent / "web/matter"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed.")


def run_in_node(tmp_path: Path, script: str) -> None:
    """Run `script` as a module next to the web modules. A failed assertion in it fails the test."""
    shutil.copytree(WEB, tmp_path / "web")
    (tmp_path / "web/package.json").write_text('{"type": "module"}', encoding="utf-8")
    source = 'import assert from "node:assert/strict";\n' + script
    (tmp_path / "web/check.js").write_text(source, encoding="utf-8")
    result = subprocess.run(["node", "check.js"], cwd=tmp_path / "web", capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
