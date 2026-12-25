"""Tests for the CI scripts that decide which jobs a pull request or a push runs."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[3] / ".github" / "check-scope.sh"
SELECT = SCRIPT.with_name("select-jobs.sh")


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
        (["tests/python/matter/test_reference_harness.py"], "false", "true", "false"),
        (["scripts/gen_project_reference.py"], "false", "true", "true"),
        ([".github/workflows/ci.yml"], "true", "true", "true"),
    ],
)
def test_scope_flags(paths: list[str], docs: str, test: str, package: str) -> None:
    assert _scope(*paths) == {"docs": docs, "test": test, "package": package}


def _git(repo: Path, *args: str) -> str:
    """Run git in the throwaway repository and return its stripped output."""
    cmd = ["git", "-c", "user.name=ci", "-c", "user.email=ci@example.com", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def _commit(repo: Path, path: str, text: str) -> str:
    """Write one file, commit it, and return the new commit SHA."""
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text, encoding="utf-8")
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", path)
    return _git(repo, "rev-parse", "HEAD")


def _select(repo: Path, event: str, base: str = "") -> dict[str, str]:
    """Return the job flags that select-jobs.sh prints for the checkout in repo."""
    env = {"PATH": os.environ["PATH"], "EVENT": event, "BASE": base}
    out = subprocess.run(["bash", str(SELECT)], cwd=repo, env=env, capture_output=True, text=True, check=True)
    return dict(line.split("=", 1) for line in out.stdout.split())


def _pull_request_checkout(repo: Path, pr_path: str, target: str = "main") -> str:
    """Build a merge checkout where the target gains a code change after the PR branch starts.

    Return the stale base SHA that the pull request event can still report (issue 203).
    """
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, "src/pkg/core.py", "x = 1\n")
    if target != "main":
        _git(repo, "checkout", "-q", "-b", target)
        _commit(repo, "src/pkg/feature.py", "y = 1\n")
    stale_base = _commit(repo, "docs/index.md", "# Docs\n")
    _git(repo, "checkout", "-q", "-b", "pr")
    _commit(repo, pr_path, "changed\n")
    _git(repo, "checkout", "-q", target)
    _commit(repo, "src/pkg/core.py", "x = 2\n")
    _git(repo, "checkout", "-q", "--detach", target)
    _git(repo, "merge", "-q", "--no-ff", "--no-edit", "pr")
    return stale_base


@pytest.mark.parametrize("target", ["main", "feat/parent"])
def test_pull_request_scope_ignores_unrelated_base_changes(tmp_path: Path, target: str) -> None:
    """A docs-only pull request skips the CPU suite even when its target gained code changes."""
    stale_base = _pull_request_checkout(tmp_path, "docs/how-to/guide.md", target)
    expected = {"docs": "true", "test": "false", "package": "false"}
    assert _select(tmp_path, "pull_request", stale_base) == expected
    assert _select(tmp_path, "pull_request") == expected


def test_retargeting_a_stacked_pull_request_rechecks_the_same_head(tmp_path: Path) -> None:
    """A parent branch can carry source changes that become part of the PR when its target changes."""
    workflow = (SCRIPT.parent / "workflows/ci.yml").read_text()
    trigger = yaml.load(workflow, Loader=yaml.BaseLoader)["on"]["pull_request"]
    assert {"opened", "synchronize", "reopened", "edited"} <= set((trigger or {}).get("types", []))
    assert "branches" not in trigger and "branches-ignore" not in trigger

    _pull_request_checkout(tmp_path, "docs/change.md", target="feat/parent")
    assert _select(tmp_path, "pull_request") == {"docs": "true", "test": "false", "package": "false"}
    _git(tmp_path, "checkout", "-q", "--detach", "main")
    _git(tmp_path, "merge", "-q", "--no-ff", "--no-edit", "pr")
    assert _select(tmp_path, "pull_request") == {"docs": "true", "test": "true", "package": "true"}


def test_pull_request_scope_keeps_its_own_code_changes(tmp_path: Path) -> None:
    _pull_request_checkout(tmp_path, "src/pkg/new.py")
    assert _select(tmp_path, "pull_request") == {"docs": "false", "test": "true", "package": "true"}


def test_push_scope_uses_before_and_falls_back_to_all_jobs(tmp_path: Path) -> None:
    """A push diffs from the event before SHA; a missing or unknown base selects every job."""
    _git(tmp_path, "init", "-q", "-b", "main")
    before = _commit(tmp_path, "docs/index.md", "# Docs\n")
    _commit(tmp_path, "src/pkg/core.py", "x = 1\n")
    every = {"docs": "true", "test": "true", "package": "true"}
    assert _select(tmp_path, "push", before) == {"docs": "false", "test": "true", "package": "true"}
    assert _select(tmp_path, "push", "0" * 40) == every
    assert _select(tmp_path, "workflow_dispatch") == every
    assert _select(tmp_path, "pull_request") == every
