"""Check paths in living docs against the repository and installed physics package."""

import re
from pathlib import Path

import matter_physics

REPO = Path(__file__).resolve().parents[3]
LIVING_DIRS = ("tutorials", "how-to", "reference", "explanation")
TICK_RE = re.compile(r"`([^`\s]+)`")
PATH_SUFFIXES = (".py", ".md", ".js", ".css", ".html", ".toml", ".sh", ".txt", ".json", ".yml", ".yaml")
# Output and environment folders that exist only after a run or an install.
GENERATED_ROOTS = ("runs", ".venv", ".cache", ".git")
# Ignored output folders inside tracked folders.
GENERATED_DIRS = ("experiments/results/",)
PACKAGE = REPO / "src" / "evolutionary_neural_networks"
PHYSICS = Path(matter_physics.__path__[0])


def _living_docs() -> list[Path]:
    """Return the root docs and every Markdown file in the living docs sections."""
    files = [REPO / "README.md", REPO / "AGENTS.md", REPO / "CONTRIBUTING.md"]
    for name in LIVING_DIRS:
        files.extend(sorted((REPO / "docs" / name).glob("*.md")))
    return [path for path in files if path.exists()]


def _is_repo_path(token: str) -> bool:
    """Return True when a backticked token reads as a path that starts at a top-level repo entry."""
    if any(mark in token for mark in "*<>{}$=:|,()") or token.startswith(("/", "-", ".venv/bin", "http")):
        return False
    first = token.split("/", 1)[0]
    if first in GENERATED_ROOTS or "/" not in token or token.startswith(GENERATED_DIRS):
        return False
    return ((REPO / first).exists() or (PACKAGE / first).exists()) and token.endswith(PATH_SUFFIXES + ("/",))


def _missing(path: Path) -> list[str]:
    """Return the backticked repo paths in a doc that do not exist."""
    found = []
    for token in TICK_RE.findall(path.read_text(encoding="utf-8")):
        token = token.rstrip(".,;")
        if token.startswith("matter_physics/"):
            missing = not (PHYSICS / token.removeprefix("matter_physics/").split(":")[0]).exists()
        else:
            missing = _is_repo_path(token) and not (REPO / token).exists() and not (PACKAGE / token).exists()
        if missing:
            found.append(f"{path.relative_to(REPO)}: {token}")
    return found


def test_living_docs_name_only_existing_repo_paths() -> None:
    problems = [line for path in _living_docs() for line in _missing(path)]
    assert problems == [], "\n" + "\n".join(problems)
