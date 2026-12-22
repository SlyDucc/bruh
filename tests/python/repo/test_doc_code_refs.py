"""Tests that the files, names, flags, and presets that the listed pages cite exist in the code."""

import argparse
import ast
import importlib
import importlib.util
import re
import subprocess
import sys
from functools import cache
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_NAME = "evolutionary_neural_networks"
PACKAGE = ROOT / "src" / PACKAGE_NAME

SANDBOX_PAGE = "docs/how-to/use-the-physics-sandbox.md"
STAGES_PAGE = "docs/how-to/run-matter-evolution-stages.md"
PHYSICS_PAGE = "docs/explanation/material-world-physics.md"
AGENT_PAGE = "docs/explanation/agent-loop-and-learning.md"
# Add a page here to give it every check below.
PAGES = [
    SANDBOX_PAGE,
    STAGES_PAGE,
    PHYSICS_PAGE,
    AGENT_PAGE,
    "docs/how-to/profile-world-step-speed.md",
    "docs/how-to/run-tests-and-checks.md",
]
# Pages whose preset names must match the sandbox preset registry.
PRESET_PAGES = [SANDBOX_PAGE]
PRESETS_FILE = PACKAGE / "viewer" / "sandbox" / "presets.py"

TICK_RE = re.compile(r"`([^`]+)`")
PATH_RE = re.compile(r"(?:[\w.-]+/)*[\w.-]+\.py")
FILE_NAME_RE = re.compile(r"`((?:[\w.-]+/)*[\w.-]+\.py):(\w+)`")
IN_FILE_RE = re.compile(r"`(\w+)` (?:in|from) `((?:[\w.-]+/)*[\w.-]+\.py)`")
FLAG_RE = re.compile(r"(?<![\w-])--[a-z][\w-]*")
CLASS_ATTR_RE = re.compile(r"^([A-Z]\w+)\.(\w+)$")


def _lines(page: str) -> list[tuple[int, str, bool]]:
    """Return `(line number, text, in a code fence)` for every line of a page."""
    out, fenced = [], False
    for number, line in enumerate((ROOT / page).read_text(encoding="utf-8").splitlines(), start=1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        out.append((number, line, fenced))
    return out


def _spans(page: str) -> list[tuple[int, str]]:
    """Return `(line number, text)` for every backticked span outside code fences."""
    return [(n, span) for n, line, fenced in _lines(page) if not fenced for span in TICK_RE.findall(line)]


@cache
def _tracked_py() -> frozenset[str]:
    """Return the repo-relative path of every tracked Python file."""
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return frozenset(out.split())


def _files_for(ref: str) -> list[Path]:
    """Return the tracked files that a doc path names, as a full path or a path suffix."""
    return [ROOT / p for p in sorted(_tracked_py()) if p == ref or p.endswith("/" + ref)]


@cache
def _top_names(path: Path) -> frozenset[str]:
    """Return the top-level function, class, and constant names that a Python file defines."""
    names = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return frozenset(names)


@cache
def _class_members() -> dict[str, frozenset[str]]:
    """Return the member names of every top-level class in the package, keyed by class name."""
    members: dict[str, set[str]] = {}
    for path in PACKAGE.rglob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ClassDef):
                found = members.setdefault(node.name, set())
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        found.add(item.target.id)
                    elif isinstance(item, ast.Assign):
                        found.update(t.id for t in item.targets if isinstance(t, ast.Name))
                    elif isinstance(item, ast.FunctionDef):
                        found.add(item.name)
    return {name: frozenset(found) for name, found in members.items()}


def _check_name_in_file(where: str, ref: str, name: str) -> list[str]:
    """Return failures when `ref` names no tracked file, or no file that defines `name`."""
    files = _files_for(ref)
    if not files:
        return [f"{where}: `{ref}` is not a tracked file"]
    if not any(name in _top_names(f) for f in files):
        return [f"{where}: `{ref}` defines no top-level `{name}`"]
    return []


def _module_ref_failures(where: str, token: str) -> list[str]:
    """Return failures for a dotted `evolutionary_neural_networks.module.name` reference."""
    parts = token.split(".")
    for end in range(len(parts), 0, -1):
        base = PACKAGE.parent.joinpath(*parts[:end])
        file = base.with_suffix(".py") if base.with_suffix(".py").is_file() else base / "__init__.py"
        if file.is_file():
            rest = parts[end:]
            return [] if not rest else _check_name_in_file(where, str(file.relative_to(ROOT)), rest[0])
    return [f"{where}: `{token}` names no module"]


@cache
def _ast_flags(path: Path) -> frozenset[str]:
    """Return every `--flag` string in the `add_argument` calls of a file."""
    flags = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            flags.update(a.value for a in node.args if isinstance(a, ast.Constant) and str(a.value).startswith("--"))
    return frozenset(flags)


class _Captured(Exception):
    """Raised to stop a `parse_args` function once it reaches its parser."""


def _parser_flags(parse_args) -> frozenset[str]:
    """Return the option strings of the parser that `parse_args` builds, without parsing anything."""
    seen = []

    def capture(self, *args, **kwargs):
        seen.append(self)
        raise _Captured

    with mock.patch.object(argparse.ArgumentParser, "parse_args", capture):
        try:
            parse_args([])
        except _Captured:
            pass
    return frozenset(f for f in seen[0]._option_string_actions if f.startswith("--"))


@cache
def _target_flags(target: str) -> frozenset[str] | None:
    """Return the flags of a script path or `-m` module name, or None when it does not resolve."""
    if target == "pytest":
        # The tests directory loads the project options as well as pytest and xdist options.
        help_text = subprocess.check_output(
            [sys.executable, "-m", "pytest", "tests/python", "--help"], cwd=ROOT, text=True
        )
        return frozenset(FLAG_RE.findall(help_text))
    if target.endswith(".py"):
        path = ROOT / target
        if not path.is_file():
            return None
        if "parse_args" not in _top_names(path):
            return _ast_flags(path)
        spec = importlib.util.spec_from_file_location(f"_doc_refs_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        # Python puts a script's own folder first on the path, so it can import the files beside it.
        with mock.patch.object(sys, "path", [str(path.parent), *sys.path]):
            spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(target)
        except ImportError:
            return None
        path = Path(module.__file__)
    if callable(getattr(module, "parse_args", None)):
        return _parser_flags(module.parse_args)
    return _ast_flags(path)


def _command_target(tokens: list[str]) -> tuple[str | None, list[str]]:
    """Return the script or module that a command line runs, and the tokens that follow it."""
    for index, token in enumerate(tokens):
        if token == "-m" and index + 1 < len(tokens):
            return tokens[index + 1], tokens[index + 2 :]
        if token.endswith(".py"):
            return token, tokens[index + 1 :]
    return None, []


def _page_commands(page: str) -> list[tuple[int, str, list[str]]]:
    """Return `(line, target, flags)` for each command line in the code fences of a page."""
    out = []
    for number, line, fenced in _lines(page):
        target, rest = _command_target(line.split()) if fenced else (None, [])
        if target:
            out.append((number, target, [t for t in rest if FLAG_RE.fullmatch(t)]))
    return out


def _missing_flags(where: str, target: str, flags: list[str]) -> list[str]:
    """Return failures for each flag that the script or module `target` does not accept."""
    known = _target_flags(target)
    if known is None:
        return [f"{where}: command runs `{target}`, which does not resolve"]
    return [f"{where}: `{target}` has no flag `{flag}`" for flag in flags if flag not in known]


def _row_script(line: str) -> str | None:
    """Return the experiment script that a table row names in backticks, if any."""
    for span in TICK_RE.findall(line):
        if span.startswith("experiments/") and span.endswith(".py"):
            return span
    return None


def _prose_targets(page: str) -> list[str]:
    """Return the scripts and modules that a page names in commands or backticks."""
    targets = {target for _, target, _ in _page_commands(page)}
    targets.update(span for _, span in _spans(page) if span.startswith("experiments/") and span.endswith(".py"))
    return sorted(targets)


@pytest.mark.parametrize("page", PAGES)
def test_backticked_python_paths_are_tracked(page: str) -> None:
    """Every backticked `path.py` names a tracked file."""
    failures = []
    for number, span in _spans(page):
        if PATH_RE.fullmatch(span) and not _files_for(span):
            failures.append(f"{page}:{number}: `{span}` is not a tracked file")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("page", PAGES)
def test_named_definitions_exist(page: str) -> None:
    """Every `file.py:name`, `name in file.py`, `Class.field`, and dotted module reference resolves."""
    failures = []
    for number, line, fenced in _lines(page):
        if fenced:
            continue
        where = f"{page}:{number}"
        for ref, name in FILE_NAME_RE.findall(line) + [(f, n) for n, f in IN_FILE_RE.findall(line)]:
            failures += _check_name_in_file(where, ref, name)
        for span in TICK_RE.findall(line):
            match = CLASS_ATTR_RE.match(span)
            if span.startswith(PACKAGE_NAME + "."):
                failures += _module_ref_failures(where, span)
            elif match and match[1] in _class_members() and match[2] not in _class_members()[match[1]]:
                failures.append(f"{where}: class `{match[1]}` has no member `{match[2]}`")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("page", PAGES)
def test_command_flags_exist(page: str) -> None:
    """Every `--flag` in a command, a table row for a script, or backticked prose is a real option."""
    failures = []
    for number, target, flags in _page_commands(page):
        failures += _missing_flags(f"{page}:{number}", target, flags)
    prose_targets = _prose_targets(page)
    for number, line, fenced in _lines(page):
        if fenced:
            continue
        row_script = _row_script(line) if line.startswith("|") else None
        for span in TICK_RE.findall(line):
            flags = FLAG_RE.findall(span)
            if row_script and flags:
                failures += _missing_flags(f"{page}:{number}", row_script, flags)
            elif row_script or not flags:
                continue
            elif not prose_targets:
                failures.append(f"{page}:{number}: `{span}` shows a flag, but the page names no script")
            else:
                known = set().union(*(_target_flags(t) or set() for t in prose_targets))
                failures += [f"{page}:{number}: no script on the page has flag `{f}`" for f in flags if f not in known]
    assert not failures, "\n".join(dict.fromkeys(failures))


def _registry_presets() -> tuple[str, ...]:
    """Return `PRESET_NAMES` from the sandbox preset module, read without importing it."""
    for node in ast.parse(PRESETS_FILE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "PRESET_NAMES":
            return ast.literal_eval(node.value)
    raise AssertionError("PRESET_NAMES not found in viewer/sandbox/presets.py")


def _presets_section(page: str) -> list[tuple[int, str]]:
    """Return the `(line, backticked name)` pairs of the `## Presets` section of a page."""
    out, inside = [], False
    for number, line, fenced in _lines(page):
        if not fenced and line.startswith("## "):
            inside = line == "## Presets"
        if inside and not fenced:
            out += [(number, s) for s in TICK_RE.findall(line) if re.fullmatch(r"[a-z]+(?:_[a-z]+)*", s)]
    return out


@pytest.mark.parametrize("page", PRESET_PAGES)
def test_preset_names_match_registry(page: str) -> None:
    """The presets section lists exactly the registry names, and every `--preset NAME` is one of them."""
    registry = _registry_presets()
    listed = _presets_section(page)
    failures = [f"{page}:{n}: `{name}` is not in PRESET_NAMES" for n, name in listed if name not in registry]
    failures += [
        f"{page}: PRESET_NAMES has `{name}`, which the Presets section omits"
        for name in registry
        if name not in {name for _, name in listed}
    ]
    for number, line, _ in _lines(page):
        failures += [
            f"{page}:{number}: `--preset {n}` is not in PRESET_NAMES"
            for n in re.findall(r"--preset ([a-z][a-z_]*)", line)
            if n not in registry
        ]
    assert listed, f"{page}: no preset names found in the Presets section"
    assert not failures, "\n".join(failures)
