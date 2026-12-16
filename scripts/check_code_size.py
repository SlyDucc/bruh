"""Check module headers and complexity, and report files and functions over the line targets."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# Line targets are review signals, not caps (ADR 0023). The check reports them and does not fail on them.
TARGET_FILE_LINES = 400
TARGET_FUNC_LINES = 60
SOFT_SECTIONS = ("files", "functions")
MAX_COMPLEXITY = 12
LIMITS = {"max_file_lines": 400, "max_func_lines": 60, "max_complexity": 12}
ROOTS = ("src", "tests", "scripts", "experiments")
ALLOWLIST_REL = "scripts/code_size_allowlist.json"
_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)

try:
    import _js_size_scan as _js_scan
except ImportError:
    _path = Path(__file__).with_name("_js_size_scan.py")
    _spec = importlib.util.spec_from_file_location("_js_size_scan", _path)
    _js_scan = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_js_scan)

scan_js_text = _js_scan.scan_js_text
js_header_ok = has_js_header = _js_scan.js_header_ok


@dataclass(frozen=True)
class PyFunction:
    name: str
    start_line: int
    end_line: int

    @property
    def span(self) -> int:
        return self.end_line - self.start_line + 1


@dataclass(frozen=True)
class Detail:
    path: str
    line: int
    message: str
    kind: str = ""
    key: str = ""

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


@dataclass
class LiveScan:
    files: dict = field(default_factory=dict)
    functions: dict = field(default_factory=dict)
    c901: dict = field(default_factory=dict)
    missing_headers: list = field(default_factory=list)
    details: list = field(default_factory=list)


def _visit_child(child, prefix, out, totals, seen):
    if isinstance(child, _FUNC_TYPES):
        seen[child.name] += 1
        suffix = f"#{seen[child.name]}" if totals[child.name] > 1 and seen[child.name] > 1 else ""
        qual = f"{prefix}{child.name}{suffix}"
        out.append(PyFunction(qual, child.lineno, child.end_lineno or child.lineno))
        _visit_node(child, f"{qual}.", out)
    elif isinstance(child, ast.ClassDef):
        _visit_node(child, f"{prefix}{child.name}.", out)
    else:
        _visit_node(child, prefix, out)


def _visit_node(node, prefix, out):
    children = list(ast.iter_child_nodes(node))
    totals = Counter(c.name for c in children if isinstance(c, _FUNC_TYPES))
    seen = Counter()
    for child in children:
        _visit_child(child, prefix, out, totals, seen)


def _functions_from_tree(tree):
    out = []
    _visit_node(tree, "", out)
    return out


def scan_python_text(text):
    try:
        return _functions_from_tree(ast.parse(text))
    except SyntaxError:
        return []


python_functions = scan_py_text = py_functions = scan_python_text


def _py_header_ok_tree(tree):
    doc = ast.get_docstring(tree)
    if not doc:
        return False
    lines = doc.splitlines()
    first = lines[0].strip() if lines else ""
    return 10 <= len(first) <= 200


def py_header_ok(text):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    return _py_header_ok_tree(tree)


def collect_files(root=".", include_untracked=False):
    root_path = Path(root)
    commands = [["git", "ls-files", "--", *ROOTS]]
    if include_untracked:
        commands.append(["git", "ls-files", "--others", "--exclude-standard", "--", *ROOTS])
    found = set()
    for argv in commands:
        proc = subprocess.run(argv, cwd=root_path, capture_output=True, text=True)
        if proc.returncode == 0:
            found.update(line.strip() for line in proc.stdout.splitlines() if line.strip())
    return sorted(p for p in found if p.endswith((".py", ".js")))


def _record_func(live, rel, fn):
    key = f"{rel}::{fn.name}"
    live.functions[key] = max(live.functions.get(key, 0), fn.span)
    msg = f"function {fn.name} has {fn.span} lines (target {TARGET_FUNC_LINES})"
    live.details.append(Detail(rel, fn.start_line, msg, "functions", key))


def _scan_py_into(live, rel, text):
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        live.details.append(Detail(rel, exc.lineno or 1, f"parse error: {exc.msg}", "parse", rel))
        return
    if not _py_header_ok_tree(tree):
        live.missing_headers.append(rel)
        live.details.append(Detail(rel, 1, "missing or invalid module-purpose header", "missing_headers", rel))
    for fn in _functions_from_tree(tree):
        if fn.span > TARGET_FUNC_LINES:
            _record_func(live, rel, fn)


def _scan_js_into(live, rel, text):
    if not js_header_ok(text):
        live.missing_headers.append(rel)
        live.details.append(Detail(rel, 1, "missing or invalid module-purpose header", "missing_headers", rel))
    found = scan_js_text(text)
    totals = Counter(fn.name for fn in found)
    seen = Counter()
    for fn in found:
        seen[fn.name] += 1
        suffix = f"#{seen[fn.name]}" if totals[fn.name] > 1 and seen[fn.name] > 1 else ""
        named = _js_scan.JsFunction(f"{fn.name}{suffix}", fn.start_line, fn.end_line)
        if named.span > TARGET_FUNC_LINES:
            _record_func(live, rel, named)


def _parse_c901(output, root):
    try:
        data = json.loads(output) if output.strip() else []
    except json.JSONDecodeError as exc:
        return {}, [Detail("pyproject.toml", 1, f"unparsable ruff C901 output: {exc}", "parse", "ruff")]
    result, details = {}, []
    for item in data:
        if item.get("code") != "C901":
            continue
        raw = Path(str(item.get("filename", "")))
        path = str(raw.resolve().relative_to(root.resolve())) if raw.is_absolute() else str(raw)
        message = str(item.get("message", ""))
        match = re.search(r"`([^`]+)`", message)
        func = match.group(1) if match else "<unknown>"
        match = re.search(r"\((\d+)\s*>", message) or re.search(r"complexity is (\d+)", message)
        cx = int(match.group(1)) if match else MAX_COMPLEXITY + 1
        line = int((item.get("location") or {}).get("row") or 1)
        key = f"{path}::{func}"
        result[key] = max(result.get(key, 0), cx)
        details.append(Detail(path, line, f"complexity {cx} in {func}", "c901", key))
    return result, details


def run_c901(root=".", files=None):
    root_path = Path(root)
    py_files = [f for f in (files or []) if f.endswith(".py")]
    if not py_files:
        return {}, []
    if importlib.util.find_spec("ruff") is not None:
        argv = [sys.executable, "-m", "ruff"]
    else:
        argv = (
            [shutil.which("ruff") or sys.executable, "-m", "ruff"]
            if shutil.which("ruff")
            else [sys.executable, "-m", "ruff"]
        )
    argv += ["check", "--isolated", "--select", "C901"]
    argv += ["--config", f"lint.mccabe.max-complexity={MAX_COMPLEXITY}", "--output-format", "json", *py_files]
    proc = subprocess.run(argv, cwd=root_path, capture_output=True, text=True)
    return _parse_c901(proc.stdout, root_path)


def compute_live(root=".", include_untracked=False):
    root_path = Path(root)
    live = LiveScan()
    files = collect_files(root_path, include_untracked)
    for rel in files:
        text = (root_path / rel).read_text(encoding="utf-8", errors="replace")
        count = len(text.splitlines())
        if count > TARGET_FILE_LINES:
            live.files[rel] = count
            msg = f"file has {count} lines (target {TARGET_FILE_LINES})"
            live.details.append(Detail(rel, 1, msg, "files", rel))
        if rel.endswith(".py"):
            _scan_py_into(live, rel, text)
        else:
            _scan_js_into(live, rel, text)
    live.c901, c901_details = run_c901(root_path, files)
    live.details.extend(c901_details)
    live.missing_headers = sorted(set(live.missing_headers))
    return live


def _empty_allowlist():
    return {"limits": dict(LIMITS), "files": {}, "functions": {}, "c901": {}, "missing_headers": []}


def _normalize_allowlist(data):
    out = _empty_allowlist()
    if not isinstance(data, dict):
        return out
    for section in ("files", "functions", "c901", "limits"):
        if isinstance(data.get(section), dict):
            out[section] = {str(k): int(v) for k, v in data[section].items()}
    if isinstance(data.get("missing_headers"), list):
        out["missing_headers"] = sorted({str(p) for p in data["missing_headers"]})
    out["limits"] = {**LIMITS, **out["limits"]}
    return out


def load_allowlist(path):
    target = Path(path)
    return _empty_allowlist() if not target.exists() else _normalize_allowlist(json.loads(target.read_text()))


def allowlist_from_live(live):
    out = _empty_allowlist()
    out["c901"] = dict(sorted(live.c901.items()))
    out["missing_headers"] = sorted(live.missing_headers)
    return out


def _sorted_strs(problems):
    return [str(p) for p in sorted(set(problems), key=lambda d: (d.path, d.line, d.message))]


def _validate_numeric(live, section, allowed):
    actual_map = getattr(live, section)
    problems = []
    for key, actual in sorted(actual_map.items()):
        found = next((d for d in live.details if d.kind == section and d.key == key), None)
        path, line = (found.path, found.line) if found else (key.split("::", 1)[0], 1)
        if key not in allowed:
            problems.append(Detail(path, line, f"{section} violation not allowlisted: {key} ({actual})"))
        elif actual > allowed[key]:
            msg = f"{section} violation exceeds allowlist cap {allowed[key]}: {key} ({actual})"
            problems.append(Detail(path, line, msg))
    for key in sorted(allowed):
        if key not in actual_map:
            problems.append(Detail(key.split("::", 1)[0], 1, f"stale {section} allowlist entry: {key}"))
    return problems


def _validate_problems(live, allowlist, require_empty=False):
    allow = _normalize_allowlist(allowlist)
    problems = _validate_numeric(live, "c901", allow["c901"])
    for section in SOFT_SECTIONS:
        for key in sorted(allow[section]):
            msg = f"{section} allowlist entry has no effect, remove it (ADR 0023): {key}"
            problems.append(Detail(ALLOWLIST_REL, 1, msg))
    headers = allow["missing_headers"]
    problems += [Detail(p, 1, f"missing header not allowlisted: {p}") for p in live.missing_headers if p not in headers]
    problems += [Detail(p, 1, f"stale missing_headers entry: {p}") for p in headers if p not in live.missing_headers]
    if require_empty:
        for key in sorted(allow["c901"]):
            problems.append(Detail(ALLOWLIST_REL, 1, f"allowlist must be empty but c901 has: {key}"))
        for rel in allow["missing_headers"]:
            problems.append(Detail(ALLOWLIST_REL, 1, f"allowlist must be empty but missing_headers has: {rel}"))
    return problems


def review_notes(live):
    """Return one line for each file or function over its line target. These lines never fail the check."""
    notes = [d for d in live.details if d.kind in SOFT_SECTIONS]
    return [f"review (ADR 0023): {text}" for text in _sorted_strs(notes)]


def validate_allowlist(live, allowlist, require_empty=False):
    return _sorted_strs(_validate_problems(live, allowlist, require_empty))


def pyproject_c901_files(root="."):
    path = Path(root) / "pyproject.toml"
    if not path.exists():
        return set()
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    lint = ((data.get("tool") or {}).get("ruff") or {}).get("lint") or {}
    ignores = lint.get("per-file-ignores") or {}
    return {str(p) for p, vals in ignores.items() if isinstance(vals, list) and "C901" in vals}


def _shrink_problems(current, base):
    cur, old = _normalize_allowlist(current), _normalize_allowlist(base)
    problems = []
    for key, cap in sorted(cur["c901"].items()):
        if key not in old["c901"]:
            problems.append(Detail(ALLOWLIST_REL, 1, f"new c901 allowlist entry: {key}"))
        elif cap > old["c901"][key]:
            problems.append(Detail(ALLOWLIST_REL, 1, f"raised cap c901 {key}: {old['c901'][key]} -> {cap}"))
    for rel in cur["missing_headers"]:
        if rel not in old["missing_headers"]:
            problems.append(Detail(ALLOWLIST_REL, 1, f"new missing_headers allowlist entry: {rel}"))
    return problems


def check_shrink_only(current, base):
    return _sorted_strs(_shrink_problems(current, base))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check one-job size, complexity, and header limits.")
    parser.add_argument("--include-untracked", action="store_true", help="also scan untracked files in the roots")
    parser.add_argument("--check-base", metavar="GIT_REF", default=None, help="shrink-only vs ref; absent base passes")
    parser.add_argument("--require-empty", action="store_true", help="fail if any allowlist section is non-empty")
    parser.add_argument("--update-allowlist", action="store_true", help="regenerate the allowlist from live violations")
    parser.add_argument("--root", default=".", help="repository root to scan (default: current directory)")
    args = parser.parse_args(argv)
    root = Path(args.root)
    live = compute_live(root, args.include_untracked)
    if args.update_allowlist:
        target = root / ALLOWLIST_REL
        target.parent.mkdir(parents=True, exist_ok=True)
        data = allowlist_from_live(live)
        target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        print(f"wrote {target}: files={len(data['files'])} functions={len(data['functions'])}")
        print(f"c901={len(data['c901'])} missing_headers={len(data['missing_headers'])}")
        return 1 if any(d.kind == "parse" for d in live.details) else 0
    allowlist = load_allowlist(root / ALLOWLIST_REL)
    problems = _validate_problems(live, allowlist, args.require_empty)
    configured = pyproject_c901_files(root)
    allowed_files = {key.split("::", 1)[0] for key in allowlist["c901"]}
    for rel in sorted(configured - allowed_files):
        problems.append(Detail("pyproject.toml", 1, f"C901 per-file-ignore without allowlist entry: {rel}"))
    for rel in sorted(allowed_files - configured):
        problems.append(Detail(rel, 1, "C901 allowlist file missing from per-file-ignores"))
    problems.extend(d for d in live.details if d.kind == "parse")
    if args.check_base:
        proc = subprocess.run(
            ["git", "show", f"{args.check_base}:{ALLOWLIST_REL}"], cwd=root, capture_output=True, text=True
        )
        if proc.returncode != 0:
            print(f"note: no allowlist at {args.check_base}; shrink-only check passes (baseline)", file=sys.stderr)
        else:
            try:
                base = _normalize_allowlist(json.loads(proc.stdout))
            except json.JSONDecodeError:
                base = _empty_allowlist()
            problems.extend(_shrink_problems(allowlist, base))
    for note in review_notes(live):
        print(note)
    if problems:
        for problem in _sorted_strs(problems):
            print(problem)
        return 1
    print("code size check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
