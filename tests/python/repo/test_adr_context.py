"""Check the ADR map against the repository and exercise planned and changed paths."""

import subprocess
import sys
from pathlib import Path

import pytest

from scripts import adr_context as router

PACKAGE = "src/evolutionary_neural_networks"


def test_scope_map_names_current_paths():
    """Loading the real catalog checks IDs and covers every accepted or proposed decision."""
    for file, _, status, group, paths in router.catalog().values():
        if status == "rejected" and paths:
            assert group == "background", file
        for path in paths:
            assert path and not Path(path).is_absolute() and ".." not in Path(path).parts
            assert (router.ROOT / path).exists(), (file, path)


def test_planned_files_and_tests_share_one_decision():
    paths = [
        Path(f"{PACKAGE}/matter/fluids/flow.py"),
        Path("tests/python/matter/fluids/test_pipe_flow.py"),
    ]
    output = router.render(paths)
    assert output.count("docs/adr/0020-") == 1
    assert "docs/adr/0012-" in output
    assert "docs/adr/0015-" not in output
    assert "docs/adr/0022-" not in output
    assert output == router.render(paths[::-1])
    assert "docs/adr/0020-" not in router.render([Path(f"{PACKAGE}/matter/physics/move.py.bak")])


def test_future_paths_and_advisory_context():
    output = router.render([Path(f"{PACKAGE}/scenarios/new.py")])
    assert "docs/adr/0017-" in output
    assert "docs/adr/0004-" not in output
    brain = router.render([Path(f"{PACKAGE}/brains/growing/step.py")])
    assert "docs/adr/0004-" in brain.split("Background")[1]
    assert "docs/adr/0004-" not in router.render([Path(f"{PACKAGE}/brains/io.py")])
    assert router.render([Path("docs_extra/new.md")]) == "No matching ADRs."


def test_frontmatter_controls_routing(tmp_path, monkeypatch):
    monkeypatch.setattr(router, "ROOT", tmp_path)
    monkeypatch.setattr(router, "ADR", tmp_path)
    scope = tmp_path / "scopes.toml"
    scope.write_text('[paths]\n0001 = ["src"]\n[conventions]\n[background]\n')
    adr = tmp_path / "0001-example.md"
    for status in ("accepted", "proposed", "superseded", "rejected"):
        adr.write_text(f'---\ntitle: "0001: Example"\nstatus: {status}\n---\nstatus: accepted\n')
        output = router.render([Path("src/new.py")])
        if status == "proposed":
            assert output.startswith("Proposals (advisory)")
        if status == "accepted":
            assert output.startswith("Governing decisions")
        assert ("0001: Example" in output) == (status in {"accepted", "proposed"})
    adr.write_text("---\ntitle: Example\nstatus: accepted\n---\n")
    scope.write_text("[paths]\n[conventions]\n[background]\n")
    with pytest.raises(ValueError, match="0001"):
        router.catalog()


def test_diff_includes_both_sides_of_moves_and_untracked_files(tmp_path, monkeypatch):
    monkeypatch.setattr(router, "ROOT", tmp_path)

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    (tmp_path / "old").write_text("first")
    git("add", "old")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-qm",
        "base",
    )
    git("mv", "old", "new name")
    (tmp_path / "extra").touch()
    assert set(router.changed_paths("HEAD")) == {"old", "new name", "extra"}


def test_cli_rejects_outside_paths():
    result = subprocess.run(
        [sys.executable, router.__file__, "../outside"], check=False, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "repository-relative" in result.stderr
