"""Static checks for the matter viewer frontend.

There is no JS test runner in this repo, so these follow the pattern in
test_web_compare.py: read the served web sources and assert the required
structure. No browser or server runs here.
"""

import re
import tomllib
from pathlib import Path

import numpy as np

import evolutionary_neural_networks
from evolutionary_neural_networks.sim_adapter.agents.bodies import Bodies
from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer.render import (
    OVERLAY_NAMES,
    STATE_NAMES,
    encode_agents,
    encode_host_snapshot,
    palette_info,
)

WEB = Path(evolutionary_neural_networks.__file__).parent / "web"
FRONTEND_FILES = [
    "matter_viewer.html",
    "matter/viewer.css",
    "matter/workspace.css",
    "matter/decode.js",
    "matter/canvas.js",
    "matter/main.js",
    "matter/dock.js",
    "matter/training.js",
    "matter/run_list.js",
    "matter/season.js",
    "matter/monitor.js",
    "matter/metrics_chart.js",
    "matter/line_chart.js",
    "matter/view3d/geom.js",
    "matter/view3d/view3d.js",
]


def _read(name: str) -> str:
    return (WEB / name).read_text()


def test_frontend_files_exist() -> None:
    for name in FRONTEND_FILES:
        assert (WEB / name).is_file(), name


def test_matter_frontend_is_in_package_data() -> None:
    pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())
    packages = data["tool"]["scikit-build"]["wheel"]["packages"]
    assert "src/evolutionary_neural_networks" in packages
    for pattern in ("matter/*.js", "matter/*.css", "matter/*/*.js", "matter/*/*.css"):
        assert list(WEB.glob(pattern)), pattern


def test_state_fetch_orders_by_request_not_server_version() -> None:
    """A restarted server counts X-Version from 0 again; an open page must still accept its snapshots."""
    main = _read("matter/main.js")
    assert "seq < appliedStateSeq" in main
    assert "nextVersion < version" not in main


def test_system_and_explicit_dark_themes_use_the_same_palette():
    css = _read("css/tokens.css")

    def declarations(selector):
        block = css.split(selector, 1)[1].split("{", 1)[1].split("}", 1)[0]
        return dict(re.findall(r"([\w-]+)\s*:\s*([^;]+);", block))

    automatic = declarations(':root:not([data-theme="light"])')
    assert automatic["color-scheme"] == "dark"
    assert declarations(':root[data-theme="dark"]') == automatic


def test_html_links_tokens_and_module_without_inline_script() -> None:
    html = _read("matter_viewer.html")
    assert 'href="css/tokens.css"' in html
    assert 'href="matter/viewer.css"' in html
    assert 'href="matter/workspace.css"' in html
    assert '<script type="module" src="matter/main.js">' in html
    assert html.count("<script") == 1  # no inline script body
    assert "http://" not in html
    assert "https://" not in html


def test_js_has_no_forbidden_constructs() -> None:
    for path in sorted((WEB / "matter").rglob("*.js")):
        src = path.read_text()
        for forbidden in ("innerHTML", "outerHTML", "eval(", "http://", "https://"):
            assert forbidden not in src, f"{path.name}: {forbidden}"


def test_css_uses_only_token_colors() -> None:
    css = _read("matter/viewer.css") + _read("matter/workspace.css")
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


def test_geom3d_exports_and_packing_rules() -> None:
    geom = _read("matter/view3d/geom.js")
    assert "export function packMarkers" in _read("matter/view3d/markers.js")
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
    assert 'from "./color.js"' in geom
    assert 'from "./canvas.js"' not in geom  # pure 3D geometry must not depend on the 2D canvas renderer
    assert "dequantize" in geom
    # Translucency by state, and the shared 10-float instance stride.
    assert "0.55" in geom and "0.35" in geom
    assert "INSTANCE_STRIDE = 10" in geom
    # Buffers are reused through the caller-owned scratch object.
    assert "scratch" in geom


def test_view3d_webgl2_renderer_and_fallback() -> None:
    view = _read("matter/view3d/view3d.js")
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
        "show-shell",
        "cut-x",
        "cut-y",
        "cut-z",
        "reset-cuts",
        "overlay-scale",
        "reset-3d",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert "3D view unavailable: WebGL2 is not supported in this browser." in html
    assert '<p id="fallback3d" class="muted" hidden>' in html
    assert "Show shell" in html
    assert "Reset 3D" in html


def test_main_wires_shared_selection_into_3d() -> None:
    main = _read("matter/main.js")
    assert "createView3D" in main
    assert "view3d.update" in main
    assert "view3d.setInfo" in main
    assert "view3d.resetCamera" in main
    # Unsupported WebGL2 hides the canvas and controls, shows the note.
    assert "els.fallback3d.hidden = false" in main
    assert "els.cuts.hidden = true" in main
    # 3D picks flow back into the shared inspector selection.
    assert "onPick" in main


def test_view3d_reads_clear_color_from_theme_token() -> None:
    view = _read("matter/view3d/view3d.js")
    assert '"--surface-subtle"' in view
    assert '"--s0"' not in view  # slot colors are read as --s0..--s7 below
    assert "`--s${i}`" in view
    css = _read("matter/viewer.css")
    assert "#view3d" in css
    assert "var(--surface-subtle)" in css


def test_view3d_instance_layout_from_geom3d() -> None:
    geom = _read("matter/view3d/geom.js")
    assert "export const INSTANCE_STRIDE = 10" in geom
    offsets = re.search(
        r"INSTANCE_OFFSETS\s*=\s*\{\s*pos:\s*(\d+),\s*scale:\s*(\d+),\s*color:\s*(\d+)\s*\}",
        geom,
    )
    assert offsets is not None
    assert tuple(int(group) for group in offsets.groups()) == (0, 3, 6)
    assert "INSTANCE_OFFSETS_BYTES" in geom
    assert "INSTANCE_STRIDE_BYTES" in geom
    view = _read("matter/view3d/view3d.js")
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
    geom = _read("matter/view3d/geom.js")
    cam = re.search(r"export function defaultCamera\(.*\n\}", geom, flags=re.DOTALL)
    assert cam is not None
    body = cam.group(0)
    assert "CAMERA_FOV" in body
    assert "sizeY / 2" in body
    assert "0.35" not in body
    assert "export const CAMERA_FOV" in geom


def _sample_wire_payload() -> dict:
    """Include a burning cell so the wire comparison also exercises the optional mask."""
    shape = (4, 4, 4)
    coarse = (2, 2, 2)
    cells = Cells(
        material=np.zeros(shape, dtype=np.uint8),
        temp=np.full(shape, 20.0, dtype=np.float32),
        charge=np.zeros(shape, dtype=np.uint8),
        burn=np.zeros(shape, dtype=np.uint8),
        age=np.zeros(shape, dtype=np.uint16),
        light=np.zeros(shape, dtype=np.float32),
        odor=np.zeros(coarse, dtype=np.float32),
        sound=np.zeros(coarse, dtype=np.float32),
    )
    cells.material[1, 2, 1] = 1
    cells.burn[1, 2, 1] = 6
    bodies = Bodies(
        pos=np.array([[1, 1, 1]], dtype=np.int32),
        facing=np.array([0], dtype=np.int32),
        energy=np.array([10.0], dtype=np.float32),
        health=np.array([1.0], dtype=np.float32),
        body_temp=np.array([20.0], dtype=np.float32),
        grounded=np.array([True], dtype=bool),
        inv_mat=np.zeros((1, 1), dtype=np.uint8),
        inv_temp=np.zeros((1, 1), dtype=np.float32),
        inv_age=np.zeros((1, 1), dtype=np.uint16),
        inv_burn=np.zeros((1, 1), dtype=np.uint8),
        inv_has=np.zeros((1, 1), dtype=bool),
        alive=np.array([True], dtype=bool),
    )
    empty = np.array([True, False], dtype=bool)
    return encode_host_snapshot(step=1, tick=4, cells=cells, bodies=bodies, empty_mask=empty)


def test_snapshot_wire_contract_matches_decode_js() -> None:
    decode = _read("matter/decode.js")
    payload = _sample_wire_payload()

    decode_fn = re.search(r"export function decodeSnapshot\(raw\)\s*\{(.*?)\n\}", decode, flags=re.DOTALL)
    assert decode_fn is not None
    js_top_keys = set(re.findall(r"\braw\.([a-z_]+)\b", decode_fn.group(1)))
    assert js_top_keys == set(payload.keys())

    js_layer_keys = set(re.findall(r"\blayer\.([a-z_]+)\b", decode_fn.group(1)))
    for overlay_name in OVERLAY_NAMES:
        assert js_layer_keys == set(payload["overlays"][overlay_name].keys()), overlay_name

    floors_match = re.search(r"export const SPAN_FLOORS\s*=\s*\{([^}]+)\}", decode)
    assert floors_match is not None
    js_floor_keys = set(re.findall(r"([a-z_]+)\s*:", floors_match.group(1)))
    assert js_floor_keys == set(OVERLAY_NAMES)

    norm_fn = re.search(r"function normalizeAgents\(raw\)\s*\{(.*?)\n\}", decode, flags=re.DOTALL)
    assert norm_fn is not None
    js_agent_keys = set(re.findall(r"\braw\.([a-z_]+)\b", norm_fn.group(1)))
    assert js_agent_keys == set(payload["agents"].keys())


def test_palette_wire_contract_matches_frontend() -> None:
    chem = compile_catalog()
    palette = palette_info(chem)
    assert set(palette.keys()) == {"names", "colors", "states", "empty", "textures"}
    assert len(STATE_NAMES) == 4
    combined_js = "\n".join(path.read_text() for path in sorted((WEB / "matter").rglob("*.js")))
    for key in palette:
        assert f"palette.{key}" in combined_js, key
    assert set(
        encode_agents(
            Bodies(
                pos=np.zeros((0, 3), dtype=np.int32),
                facing=np.zeros((0,), dtype=np.int32),
                energy=np.zeros((0,), dtype=np.float32),
                health=np.zeros((0,), dtype=np.float32),
                body_temp=np.zeros((0,), dtype=np.float32),
                grounded=np.zeros((0,), dtype=bool),
                inv_mat=np.zeros((0, 0), dtype=np.uint8),
                inv_temp=np.zeros((0, 0), dtype=np.float32),
                inv_age=np.zeros((0, 0), dtype=np.uint16),
                inv_burn=np.zeros((0, 0), dtype=np.uint8),
                inv_has=np.zeros((0, 0), dtype=bool),
                alive=np.zeros((0,), dtype=bool),
            )
        ).keys()
    ) == set(_sample_wire_payload()["agents"].keys())


def test_dock_pages_hold_the_views_metrics_and_training_cards() -> None:
    """One dock serves every mode, so the cards sit in its pages and the 3D view stays outside it."""
    html, main = _read("matter_viewer.html"), _read("matter/main.js")
    dock = html[html.index('<div id="dock"') :]
    pages = re.findall(r'<div class="dock-page" data-page="(\w+)" hidden>', dock)
    assert pages == ["Edit", "View", "Physics", "Metrics", "Training", "Help"]
    for name in pages:
        assert f'"{name}"' in main, name

    def page(name: str) -> str:
        start = dock.index(f'data-page="{name}"')
        return dock[start : dock.find('<div class="dock-page"', start)]

    assert 'id="side"' in page("View") and 'id="top"' in page("View")
    for card in ('id="cell-info"', 'id="world"', 'id="rates"', 'id="agents"'):
        assert card in page("Metrics"), card
    assert 'id="training"' in page("Training") and 'id="monitor"' in page("Training")
    assert 'id="panel3d"' not in dock and "<aside" not in html


def test_dock_resizer_and_flat_layout() -> None:
    html = _read("matter_viewer.html")
    dock_js = _read("matter/dock.js")
    main_js = _read("matter/main.js")
    css = _read("matter/workspace.css")
    assert 'id="dock-resizer"' in html
    assert html.index('id="dock-resizer"') < html.index('id="dock"')
    assert 'role="separator"' in html
    assert "matter-dock-width" in dock_js
    assert "--dock-width" in dock_js
    assert "--dock-width" in css
    assert "border-radius: 0" in css
    assert "view3d.resize()" in main_js


def test_inplace_replay_switch_and_energy_chart() -> None:
    html = _read("matter_viewer.html")
    dock = html[html.index('<div id="dock"') :]
    metrics_page = dock[dock.index('data-page="Metrics"') : dock.index('data-page="Training"')]
    assert 'id="energy-chart"' in metrics_page
    assert 'id="world-metrics"' in metrics_page
    training_js = _read("matter/training.js")
    assert "onWorldChange" in training_js
    assert "await switchWorld()" in training_js
    main_js = _read("matter/main.js")
    assert "reloadWorldInPlace" in main_js
    assert "createEnergyChart" in main_js
    chart_js = _read("matter/metrics_chart.js")
    assert "/api/history?since=" in chart_js
    assert all(key in chart_js for key in ("energy_mean", "health_mean", "alive_count"))
    assert "lineChart(" in chart_js
    assert "MAX_ROWS" in chart_js
    assert "slice(-MAX_ROWS)" in chart_js
    assert "schedule(" in chart_js
    assert "Math.min(..." not in _read("matter/line_chart.js")


def test_agents_can_be_picked_and_followed() -> None:
    """A click tests the drawn agent bodies, and a selection with a slot moves with its agent."""
    markers = _read("matter/view3d/markers.js")
    assert "export function agentPicker" in markers
    assert "BODY[0][axis]" in markers and "[BODY, rgb]" in markers  # One box for drawing and picking.
    assert "agentPicker(" in _read("matter/view3d/view3d.js")
    assert "agentPicker(" in _read("matter/sandbox/geom3d.js")
    main = _read("matter/main.js")
    fetch = main[main.index("async function fetchState") : main.index("async function refreshStateNow")]
    assert "st.epoch !== status.epoch" in main and "!agent?.alive" in main  # Another agent can take the slot.
    assert fetch.index("followSelectedAgent()") < fetch.index("draw()")
