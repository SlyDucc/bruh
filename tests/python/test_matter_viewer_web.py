"""Static checks for the matter viewer frontend (brief 126).

There is no JS test runner in this repo, so these follow the pattern in
test_web_compare.py: read the served web sources and assert the required
structure. No browser or server runs here.
"""

import re
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

WEB = Path(evolutionary_neural_networks.__file__).parent / "web"
FRONTEND_FILES = [
    "matter_viewer.html",
    "matter/viewer.css",
    "matter/decode.js",
    "matter/canvas.js",
    "matter/main.js",
]


def _read(name: str) -> str:
    return (WEB / name).read_text()


def test_frontend_files_exist_and_stay_under_line_cap() -> None:
    for name in FRONTEND_FILES:
        path = WEB / name
        assert path.is_file(), name
        assert len(path.read_text().splitlines()) < 400, name


def test_html_links_tokens_and_module_without_inline_script() -> None:
    html = _read("matter_viewer.html")
    assert 'href="css/tokens.css"' in html
    assert 'href="matter/viewer.css"' in html
    assert '<script type="module" src="matter/main.js">' in html
    assert html.count("<script") == 1  # no inline script body
    assert "http://" not in html
    assert "https://" not in html


def test_js_has_no_forbidden_constructs() -> None:
    for path in sorted((WEB / "matter").glob("*.js")):
        src = path.read_text()
        for forbidden in ("innerHTML", "outerHTML", "eval(", "http://", "https://"):
            assert forbidden not in src, f"{path.name}: {forbidden}"


def test_css_uses_only_token_colors() -> None:
    css = _read("matter/viewer.css")
    without_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    assert not re.search(r"#[0-9a-fA-F]{3,8}(?![0-9a-zA-Z])", without_comments)
    assert "var(--status-critical)" in css


def test_canvas_size_selection_and_overlay_scale_mail135() -> None:
    css = _read("matter/viewer.css")
    assert "60vh" in css
    assert "--canvas-aspect" in css
    assert "margin-inline: auto" in css
    canvas = _read("matter/canvas.js")
    frame = re.search(r"function frameCell\(.*?\n\}", canvas, flags=re.DOTALL)
    assert frame is not None
    assert "strokeRect" in frame.group(0)
    assert "fillRect" not in frame.group(0)
    assert "overlaySnapshotT" in canvas
    decode = _read("matter/decode.js")
    assert "SPAN_FLOORS" in decode
    assert "snapshotRange" in decode
    main = _read("matter/main.js")
    assert "--canvas-aspect" in main
    assert "layer.range" in main


def test_legacy_viewer_files_unmodified() -> None:
    repo = Path(__file__).resolve().parents[2]
    rel = [
        "src/evolutionary_neural_networks/web/viewer.html",
        "src/evolutionary_neural_networks/web/viewer.js",
    ]
    result = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *rel],
        cwd=repo,
        capture_output=True,
    )
    if result.returncode not in (0, 1):
        pytest.skip(f"git unavailable or not a repository: {result.stderr!r}")
    assert result.returncode == 0, "legacy viewer.html/viewer.js must stay unmodified"
