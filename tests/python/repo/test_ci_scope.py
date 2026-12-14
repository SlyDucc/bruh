"""Tests for the CI scope script that decides which jobs a pull request runs."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / ".github" / "check-scope.sh"


def _scope(*paths: str) -> dict[str, str]:
    """Return the job flags that the scope script prints for the changed paths."""
    stdin = "".join(f"{path}\0" for path in paths)
    out = subprocess.run(["bash", str(SCRIPT)], input=stdin, capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.split())


@pytest.mark.parametrize(
    ("paths", "docs", "test", "package"),
    [
        (["docs/reference/glossary.md", "AGENTS.md"], "true", "false", "false"),
        ([".github/pull_request_template.md", ".github/ISSUE_TEMPLATE/task.md"], "false", "false", "false"),
        (["tests/python/repo/test_ci_scope.py", "docs/index.md"], "true", "false", "false"),
        (["tests/python/matter/passes/test_reference_harness.py"], "false", "true", "false"),
        (["scripts/gen_project_reference.py"], "false", "true", "true"),
        ([".github/workflows/ci.yml"], "true", "true", "true"),
    ],
)
def test_scope_flags(paths: list[str], docs: str, test: str, package: str) -> None:
    """Docs, templates, and repository tests skip the CPU suite; code and unknown paths do not."""
    assert _scope(*paths) == {"docs": docs, "test": test, "package": package}
