"""Static checks for the matter viewer frontend (brief 126).

There is no JS test runner in this repo, so these follow the pattern in
test_web_compare.py: read the served web sources and assert the required
structure. No browser or server runs here.
"""

import re
import subprocess
import tomllib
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
    "matter/geom3d.js",
    "matter/view3d.js",
]


def _read(name: str) -> str:
    return (WEB / name).read_text()


def test_frontend_files_exist_and_stay_under_line_cap() -> None:
    for name in FRONTEND_FILES:
        path = WEB / name
        assert path.is_file(), name
        assert len(path.read_text().splitlines()) < 400, name


def test_matter_frontend_is_in_package_data() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())
    patterns = data["tool"]["setuptools"]["package-data"]["evolutionary_neural_networks"]
    assert "web/matter/*.js" in patterns
    assert "web/matter/*.css" in patterns


def test_state_fetch_orders_by_request_not_server_version() -> None:
    """A restarted server counts X-Version from 0 again; an open page must still accept its snapshots."""
    main = _read("matter/main.js")
    assert "seq < appliedStateSeq" in main
    assert "nextVersion < version" not in main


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


def test_geom3d_exports_and_packing_rules() -> None:
    geom = _read("matter/geom3d.js")
    assert "export function packMarkers" in _read("matter/markers3d.js")
    for name in (
        "packInstances",
        "isCellDrawn",
        "pickVoxel",
        "defaultCamera",
        "cameraViewProj",
        "screenRay",
    ):
        assert f"export function {name}" in geom, name
    assert "CUBE_POS" in geom
    assert "CUBE_NORM" in geom
    assert "Float32Array(108)" in geom  # 36 vertices x 3 components
    assert "info.palette.empty[matId]" in geom
    assert "info.palette.states" in geom
    assert 'from "./color3d.js"' in geom
    assert 'from "./canvas.js"' not in geom  # pure 3D geometry must not depend on the 2D canvas renderer
    assert "dequantize" in geom
    # Translucency by state, and the shared 10-float instance stride.
    assert "0.55" in geom and "0.35" in geom
    assert "INSTANCE_STRIDE = 10" in geom
    # Buffers are reused through the caller-owned scratch object.
    assert "scratch" in geom


def test_view3d_webgl2_renderer_and_fallback() -> None:
    view = _read("matter/view3d.js")
    assert "export function createView3D" in view
    assert '"webgl2"' in view
    assert "drawArraysInstanced" in view
    assert "#version 300 es" in view
    assert "webglcontextlost" in view
    # Missing WebGL2 must degrade cleanly: a supported:false handle and
    # no console writes that would surface as console errors.
    assert "{ supported: false }" in view
    assert "console.error" not in view
    assert "console.log" not in view
    # Camera-motion rendering reuses cached buffers; packing is keyed on
    # the snapshot and cutaway inputs only.
    assert "packInstances" in view
    assert "bufferData" in view


def test_html_has_3d_panel_and_controls() -> None:
    html = _read("matter_viewer.html")
    for element_id in (
        "panel3d",
        "view3d",
        "fallback3d",
        "controls3d",
        "show-shell",
        "cut-y",
        "cut-y-readout",
        "cut-z-slice",
        "reset-3d",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert "3D view unavailable: WebGL2 is not supported in this browser." in html
    assert '<p id="fallback3d" class="muted" hidden>' in html
    assert "Show shell" in html
    assert "Cut Y" in html
    assert "Cut Z = slice" in html
    assert "Reset 3D" in html


def test_main_wires_shared_selection_into_3d() -> None:
    main = _read("matter/main.js")
    assert "createView3D" in main
    assert "view3d.update" in main
    assert "view3d.setInfo" in main
    assert "view3d.resetCamera" in main
    # Unsupported WebGL2 hides the canvas and controls, shows the note.
    assert "els.fallback3d.hidden = false" in main
    assert "els.controls3d.hidden = true" in main
    # 3D picks flow back into the shared inspector selection.
    assert "onPick" in main


def test_view3d_reads_clear_color_from_theme_token() -> None:
    view = _read("matter/view3d.js")
    assert '"--surface-subtle"' in view
    assert '"--s0"' not in view  # slot colors are read as --s0..--s7 below
    assert "`--s${i}`" in view
    css = _read("matter/viewer.css")
    assert "#view3d" in css
    assert "var(--surface-subtle)" in css


def test_view3d_instance_layout_from_geom3d() -> None:
    geom = _read("matter/geom3d.js")
    assert "export const INSTANCE_STRIDE = 10" in geom
    offsets = re.search(
        r"INSTANCE_OFFSETS\s*=\s*\{\s*pos:\s*(\d+),\s*scale:\s*(\d+),\s*color:\s*(\d+)\s*\}",
        geom,
    )
    assert offsets is not None
    assert tuple(int(group) for group in offsets.groups()) == (0, 3, 6)
    assert "INSTANCE_OFFSETS_BYTES" in geom
    assert "INSTANCE_STRIDE_BYTES" in geom
    view = _read("matter/view3d.js")
    for name in (
        "INSTANCE_OFFSETS",
        "INSTANCE_OFFSETS_BYTES",
        "INSTANCE_STRIDE",
        "INSTANCE_STRIDE_BYTES",
    ):
        assert name in view, name
    bind = view[view.index("function bindInstances") : view.index("function upload")]
    assert "INSTANCE_OFFSETS_BYTES" in bind
    assert "INSTANCE_STRIDE_BYTES" in bind
    # No numeric literal layout in the instanced binding: no all-numeric
    # [loc, size, offset] tuples and no literal stride or offset counts.
    assert not re.search(r"\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]", bind)
    assert not re.search(r"\b(40|28|24|12)\b", bind)
    assert "count * INSTANCE_STRIDE" in view


def test_view3d_framing_mail135() -> None:
    css = _read("matter/viewer.css")
    block = re.search(r"#view3d\s*\{(.*?)\}", css, flags=re.DOTALL)
    assert block is not None
    assert "aspect-ratio" in block.group(1)
    assert "70vh" in block.group(1)
    geom = _read("matter/geom3d.js")
    cam = re.search(r"export function defaultCamera\(.*\n\}", geom, flags=re.DOTALL)
    assert cam is not None
    body = cam.group(0)
    assert "CAMERA_FOV" in body
    assert "Math.sqrt" in body
    assert "Math.sin" in body
    assert "sizeY / 2" in body
    assert "0.35" not in body
    assert "export const CAMERA_FOV" in geom
