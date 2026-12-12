"""Render the package map from tracked Python and JavaScript files."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

ROOTS = ("src/evolutionary_neural_networks/", "scripts/", "tests/python/", "experiments/")
HEADER = (
    "---",
    "type: Reference",
    'title: "Package map: project modules by folder"',
    'description: "Lists every tracked Python and JavaScript file by folder, with its module summary."',
    "status: active",
    "tags:",
    "  - packages",
    "  - modules",
    "  - reference",
    "---",
)


def tracked_files(root: Path) -> list[str]:
    """Return the sorted tracked Python and JavaScript files for the package map."""
    proc = subprocess.run(
        ["git", "ls-files", "--", *ROOTS],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    files = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return sorted(path for path in files if path.endswith((".py", ".js")))


_ABBREVIATIONS = {"e.g", "i.e", "vs", "etc", "Dr", "Mr", "Mrs"}


def _first_sentence(text: str) -> str:
    """Return the first sentence of a summary, with all white space collapsed."""
    flat = " ".join(text.split())
    for index, char in enumerate(flat):
        if char != "." or index + 1 < len(flat) and flat[index + 1] != " ":
            continue
        token = flat[flat.rfind(" ", 0, index) + 1 : index]
        if len(token) > 1 and token not in _ABBREVIATIONS:
            return flat[: index + 1]
    return flat


_STE_WORDS = {"remove": "delete", "select": "choose", "provides": "gives", "utilize": "use"}


def _ste_fix(text: str) -> str:
    """Return a summary with words that the STE word list rejects replaced."""
    text = re.sub(r"\bPytest\b", "pytest", text)
    text = re.sub(r"(?<![\w/])python(?!\w)", "Python", text)

    def replace(match: re.Match) -> str:
        word = match.group(0)
        fixed = _STE_WORDS[word.lower()]
        return fixed.capitalize() if word[:1].isupper() else fixed

    return re.sub(r"\b(?:remove|select|provides|utilize)\b", replace, text, flags=re.IGNORECASE)


def _limit_words(text: str) -> str:
    """Return a summary cut to at most twenty words at a clause break when one exists."""
    words = text.split()
    if len(words) <= 20:
        return text
    cut = 20
    for index in range(19, 0, -1):
        if words[index].endswith((",", ";", ":")):
            cut = index + 1
            break
    short = " ".join(words[:cut]).rstrip(",;: ")
    return short if short.endswith(".") else short + "."


def _cell(text: str) -> str:
    """Return a summary as a Markdown table cell."""
    return text.replace("|", "\\|") if text else "-"


def _py_summary(path: Path) -> str:
    """Return the first sentence of the Python module docstring in a file."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return ""
    return _first_sentence(ast.get_docstring(tree) or "")


def _js_summary(path: Path) -> str:
    """Return the first sentence of the leading comment block in a JavaScript file."""
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("//"):
            lines.append(stripped[2:].strip())
        elif stripped.startswith("/*"):
            lines.append(stripped.strip("/* ").strip())
        elif lines and stripped.startswith("*"):
            lines.append(stripped[1:].strip())
        elif lines:
            break
        elif stripped:
            break
    return _first_sentence(" ".join(lines))


def summary_for(root: Path, rel: str) -> str:
    """Return the one-sentence module summary for one tracked file."""
    path = root / rel
    raw = _py_summary(path) if rel.endswith(".py") else _js_summary(path)
    return _limit_words(_ste_fix(raw))


def group_files(files: list[str]) -> dict[str, list[str]]:
    """Group tracked files by their parent folder, in sorted folder order."""
    groups: dict[str, list[str]] = {}
    for rel in files:
        folder = rel.rsplit("/", 1)[0] if "/" in rel else "."
        groups.setdefault(folder, []).append(rel)
    return {folder: sorted(groups[folder]) for folder in sorted(groups)}


def _summary_table(groups: dict[str, list[str]]) -> list[str]:
    """Return the summary table lines with one row per folder."""
    lines = ["| Folder | Files |", "| :--- | ---: |"]
    lines.extend(f"| `{folder}` | {len(items)} |" for folder, items in groups.items())
    return lines


def _folder_section(root: Path, folder: str, items: list[str]) -> list[str]:
    """Return the module table lines for one folder."""
    lines = [f"## `{folder}`", "", "| File | Summary |", "| :--- | :--- |"]
    for rel in items:
        lines.append(f"| `{rel.rsplit('/', 1)[-1]}` | {_cell(summary_for(root, rel))} |")
    lines.append("")
    return lines


def render_package_map(root: Path) -> str:
    """Return the package map text for the tracked files under a repository root."""
    groups = group_files(tracked_files(root))
    total = sum(len(items) for items in groups.values())
    lines = [
        *HEADER,
        "",
        "# Package map: project modules by folder",
        "",
        "Do not edit this file by hand.",
        "Run `JAX_PLATFORMS=cpu .venv/bin/python scripts/gen_project_reference.py` to regenerate this file.",
        "The generator reads tracked files with `git ls-files`.",
        "Each summary is the first sentence of the module docstring or the leading JavaScript comment.",
        "",
        f"This file lists {total} files in {len(groups)} folders.",
        "",
        "## Summary",
        "",
        *_summary_table(groups),
        "",
    ]
    for folder, items in groups.items():
        lines.extend(_folder_section(root, folder, items))
    return "\n".join(lines)
