"""Contract tests for the code-size checker: hard header and complexity rules, and line-count review notes."""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


JS_SCAN = _load_module("_js_size_scan", REPO / "scripts" / "_js_size_scan.py")
CHECK = _load_module("check_code_size", REPO / "scripts" / "check_code_size.py")


def _py_spans(text):
    return {fn.name: fn.span for fn in CHECK.scan_python_text(text)}


def _js_found(text):
    return [(fn.name, fn.span) for fn in JS_SCAN.scan_js_text(text)]


def _synthetic_live():
    return CHECK.LiveScan(
        files={"big.py": 500},
        functions={"big.py::work": 70},
        c901={"big.py::branchy": 18},
        missing_headers=["nohead.py"],
    )


def _matching_allowlist():
    return {
        "c901": {"big.py::branchy": 18},
        "missing_headers": ["nohead.py"],
    }


def test_py_limits_count_nested_functions_inside_parent():
    lines = ['"""Synthetic module for nested span checks."""', "", "def outer():"]
    lines.append("    def inner():")
    lines.extend(["        return 1"] * 65)
    lines.extend(["    return inner", "", "class Box:", "    def method(self):"])
    lines.extend(["        def helper():", "            return 2", "        return helper"])
    spans = _py_spans("\n".join(lines) + "\n")
    assert spans["outer.inner"] == 66
    assert spans["outer"] == spans["outer.inner"] + 2
    assert spans["outer"] > CHECK.TARGET_FUNC_LINES
    assert spans["Box.method.helper"] == 2
    assert spans["Box.method"] == 4
    dup = "def outer():\n    def inner():\n        return 1\n    def inner():\n        return 2\n"
    assert set(_py_spans(dup)) == {"outer", "outer.inner", "outer.inner#2"}


def test_js_limits_count_nested_closures_and_ignore_braces_in_strings_and_comments():
    lines = [
        "// Module does one clear job here.",
        "export function outer() {",
        "  const a = '} {{ /* brace in a string';",
        "  // a } brace in a line comment {",
        "  /* a } brace in a block comment { */",
        "  const b = `template ${ {x: 1} } tail }`;",
        "  const inner = () => {",
        "    return 1;",
        "  };",
        "  return inner;",
        "}",
    ]
    found = dict(_js_found("\n".join(lines) + "\n"))
    assert found["outer"] == 10
    assert found["inner"] == 3
    assert found["outer"] > found["inner"]
    assert "<anonymous>" not in found
    anon = "export function f() {\n  register(() => {\n" + "    tick();\n" * 70 + "  });\n}\n"
    anon_found = dict(_js_found(anon))
    assert anon_found["<anonymous>"] > 60
    assert anon_found["f"] > anon_found["<anonymous>"]
    method = "const obj = {\n  run() {\n" + "    step();\n" * 65 + "  }\n};\n"
    assert dict(_js_found(method))["run"] > 60


def test_missing_module_header_rejected_for_py_and_js():
    py_cases = [
        ('"""Module does one clear job here."""\nx = 1\n', True),
        ("x = 1\n", False),
        ('"""Short."""\nx = 1\n', False),
        ('"""\nLong summary on the second line here.\n"""\nx = 1\n', True),
    ]
    for text, expected in py_cases:
        assert CHECK.py_header_ok(text) is expected
    js_cases = [
        ("// Module does one clear job here.\nexport const x = 1;\n", True),
        ("/* Module does one clear job here. */\nconst x = 1;\n", True),
        ("export const x = 1;\n", False),
        ("// Short.\nconst x = 1;\n", False),
        ("\n\n// Late header still does one job.\nconst x = 1;\n", True),
    ]
    for text, expected in js_cases:
        assert CHECK.js_header_ok(text) is expected
    live = CHECK.LiveScan(missing_headers=["nohead.py"])
    problems = CHECK.validate_allowlist(live, {})
    assert any("missing header not allowlisted: nohead.py" in p for p in problems)
    assert CHECK.validate_allowlist(live, {"missing_headers": ["nohead.py"]}) == []


def test_c901_violation_rejected_even_inside_allowlisted_file(tmp_path):
    live = CHECK.LiveScan(c901={"a.py::ok_branchy": 15, "a.py::bad_branchy": 20})
    problems = CHECK.validate_allowlist(live, {"c901": {"a.py::ok_branchy": 15}})
    assert any("a.py::bad_branchy" in p and "not allowlisted" in p for p in problems)
    assert not any("ok_branchy" in p for p in problems)
    branches = "".join(f"    if x == {i}:\n        total += {i}\n" for i in range(14))
    text = '"""Synthetic complex module for the C901 check."""\n\n\ndef branchy(x):\n    total = 0\n'
    (tmp_path / "branchy.py").write_text(text + branches + "    return total\n")
    result, _details = CHECK.run_c901(str(tmp_path), ["branchy.py"])
    assert result["branchy.py::branchy"] > CHECK.MAX_COMPLEXITY
    c901_live = CHECK.LiveScan(c901=dict(result))
    assert CHECK.validate_allowlist(c901_live, {"c901": dict(result)}) == []
    rejected = CHECK.validate_allowlist(c901_live, {})
    assert any("branchy.py::branchy" in p and "not allowlisted" in p for p in rejected)


def test_line_counts_over_target_are_review_notes_and_never_fail(tmp_path, capsys):
    live = _synthetic_live()
    live.details = [
        CHECK.Detail("big.py", 1, "file has 500 lines (target 400)", "files", "big.py"),
        CHECK.Detail("big.py", 7, "function work has 70 lines (target 60)", "functions", "big.py::work"),
        CHECK.Detail("big.py", 90, "complexity 18 in branchy", "c901", "big.py::branchy"),
    ]
    assert CHECK.validate_allowlist(live, _matching_allowlist()) == []
    notes = CHECK.review_notes(live)
    assert notes == [
        "review (ADR 0023): big.py:1: file has 500 lines (target 400)",
        "review (ADR 0023): big.py:7: function work has 70 lines (target 60)",
    ]
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "src").mkdir()
    body = '"""Synthetic module with one long linear function."""\n\n\ndef work():\n' + "    step = 1\n" * 450
    (tmp_path / "src" / "big.py").write_text(body)
    assert CHECK.main(["--root", str(tmp_path), "--include-untracked", "--require-empty"]) == 0
    out = capsys.readouterr().out
    assert "review (ADR 0023): src/big.py:1: file has 454 lines (target 400)" in out
    assert "function work has 451 lines (target 60)" in out
    assert "code size check passed" in out


def test_allowlist_rejects_line_count_entries_new_complexity_and_stale_entries():
    live = _synthetic_live()
    allow = _matching_allowlist()
    assert CHECK.validate_allowlist(live, allow) == []
    for section, key in (("files", "big.py"), ("functions", "big.py::work")):
        problems = CHECK.validate_allowlist(live, {**allow, section: {key: 999}})
        assert any(f"{section} allowlist entry has no effect" in p and key in p for p in problems)
    low_cap = {**allow, "c901": {"big.py::branchy": 15}}
    assert any("exceeds allowlist cap 15" in p for p in CHECK.validate_allowlist(live, low_cap))
    stale = _matching_allowlist()
    stale["c901"]["big.py::gone_branchy"] = 15
    stale["missing_headers"] = ["nohead.py", "gone.py"]
    problems = CHECK.validate_allowlist(live, stale)
    assert any("stale c901 allowlist entry: big.py::gone_branchy" in p for p in problems)
    assert any("stale missing_headers entry: gone.py" in p for p in problems)
    empty_problems = CHECK.validate_allowlist(live, allow, require_empty=True)
    assert any("must be empty" in p for p in empty_problems)
    assert CHECK.allowlist_from_live(live)["files"] == {}
    assert CHECK.allowlist_from_live(live)["functions"] == {}


def test_check_base_shrink_only_allows_equal_and_smaller_allowlists():
    base = _matching_allowlist()
    assert CHECK.check_shrink_only(base, base) == []
    smaller = {"c901": {"big.py::branchy": 14}, "missing_headers": []}
    assert CHECK.check_shrink_only(smaller, base) == []
    assert CHECK.check_shrink_only({}, base) == []


def test_check_base_shrink_only_rejects_new_entries_and_raised_caps():
    base = _matching_allowlist()
    cases = [
        ({**base, "c901": {"big.py::branchy": 18, "big.py::new_branchy": 13}}, "new c901 allowlist entry"),
        ({**base, "c901": {"big.py::branchy": 19}}, "raised cap c901 big.py::branchy: 18 -> 19"),
        ({**base, "missing_headers": ["nohead.py", "new.py"]}, "new missing_headers"),
    ]
    for current, expected in cases:
        problems = CHECK.check_shrink_only(current, base)
        assert any(expected in p for p in problems), expected


def test_pyproject_c901_per_file_ignores_match_allowlist_exactly(tmp_path):
    config = (
        "[tool.ruff.lint.per-file-ignores]\n"
        '"src/a.py" = ["C901"]\n'
        '"src/b.py" = ["E501"]\n'
        '"src/c.py" = ["C901", "E501"]\n'
    )
    (tmp_path / "pyproject.toml").write_text(config)
    configured = CHECK.pyproject_c901_files(str(tmp_path))
    assert configured == {"src/a.py", "src/c.py"}
    matching = {"c901": {"src/a.py::f": 15, "src/c.py::g": 13}}
    allowed_files = {key.split("::", 1)[0] for key in matching["c901"]}
    assert configured - allowed_files == set()
    assert allowed_files - configured == set()
    extra = {"c901": {**matching["c901"], "src/d.py::h": 14}}
    extra_files = {key.split("::", 1)[0] for key in extra["c901"]}
    assert configured - extra_files == set()
    assert extra_files - configured == {"src/d.py"}
    missing = {"c901": {"src/a.py::f": 15}}
    missing_files = {key.split("::", 1)[0] for key in missing["c901"]}
    assert configured - missing_files == {"src/c.py"}
    assert missing_files - configured == set()


def _git_stdout(args):
    done = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False)
    return done.stdout if done.returncode == 0 and done.stdout.strip() else None


def _allowlist_from_text(text):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        handle.write(text)
        path = handle.name
    return CHECK.load_allowlist(path)


def _merge_base_allowlist():
    """Allowlist at the merge-base with origin/main (fallback main), or None to skip."""
    for ref in ("origin/main", "main"):
        base = _git_stdout(["git", "merge-base", "HEAD", ref])
        if base is None:
            continue
        text = _git_stdout(["git", "show", f"{base.strip()}:scripts/code_size_allowlist.json"])
        if text is not None:
            return _allowlist_from_text(text)
    return None


def _gate_shrink_problems(current, base):
    return CHECK.check_shrink_only(current, base)


def test_live_gate_shrink_rejects_raised_cap():
    base = _matching_allowlist()
    raised = {**base, "c901": {"big.py::branchy": 19}}
    problems = _gate_shrink_problems(raised, base)
    assert any("raised cap" in problem for problem in problems)
    assert _gate_shrink_problems(base, base) == []


@pytest.mark.slow
def test_repo_code_size_and_complexity_gate():
    """Slow tier: full-repo gate duplicates the PR gate.

    The mandatory PR check `scripts/check_code_size.py` runs this same
    scan, so the live-repo test is slow-tier only. Fast siblings in
    this file (default suite): `test_py_limits_count_nested_functions_inside_parent`,
    `test_js_limits_count_nested_closures_and_ignore_braces_in_strings_and_comments`,
    `test_missing_module_header_rejected_for_py_and_js`,
    `test_c901_violation_rejected_even_inside_allowlisted_file`,
    `test_line_counts_over_target_are_review_notes_and_never_fail`,
    `test_allowlist_rejects_line_count_entries_new_complexity_and_stale_entries`,
    `test_check_base_shrink_only_allows_equal_and_smaller_allowlists`,
    `test_check_base_shrink_only_rejects_new_entries_and_raised_caps`,
    `test_pyproject_c901_per_file_ignores_match_allowlist_exactly`, and
    `test_live_gate_shrink_rejects_raised_cap`.
    """
    assert CHECK.main(["--root", str(REPO), "--require-empty"]) == 0
    base = _merge_base_allowlist()
    if base is not None:
        current = json.loads((REPO / "scripts" / "code_size_allowlist.json").read_text())
        assert _gate_shrink_problems(current, base) == []
