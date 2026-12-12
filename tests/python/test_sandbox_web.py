"""Static contract checks for the 3D physics sandbox frontend (brief 230 slice 4).

Covers brief 230 sections 1.4, 2, 3 slice 4 and 4 slice 4, as amended by
mail 232 amendments 1 (work plane), 4 (box drag-height) and 5 (ghost
plane/cut). Written failing-first: the sandbox files do not exist yet.

Pinned marker substrings the slice-4 implementer must include:
- sandbox_geom3d.js: "export function pickVoxelWithFace",
  "export function packGhostInstances", "export function packSandboxVoxels",
  "cutX", "hiddenMaterials", "plane" (pick opts carry the work plane).
- sandbox_input3d.js: "shiftKey", "Alt" or "altKey", "contextmenu",
  "DRAG_PX" (the 5px drag threshold, e.g. DRAG_PX = 5), "PageUp",
  "PageDown", "boxHeight", "Escape", "pointermove", "view3d" (the 3D
  canvas id it listens on; no "#side"/"#top" 2D canvas references).
- sandbox JS combined: "workPlane", "planeAxis", "planeIndex".
- sandbox_inspect.js: "/api/cell", "/api/agent_senses".
- matter_viewer.html: 'href="matter/sandbox.css"'.

No browser or server runs here; these are pure text checks plus one
catalog compile, following test_matter_viewer_web.py.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks
from evolutionary_neural_networks.matter.chemistry import compile_catalog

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
# New slice-4 files and their strict line caps (brief 230 section 1.4).
SANDBOX_FILES = {
    "matter/color3d.js": 100,
    "matter/markers3d.js": 100,
    "matter/math3d.js": 80,
    "matter/sandbox_edits.js": 100,
    "matter/sandbox_geom3d.js": 280,
    "matter/sandbox_input3d.js": 280,
    "matter/sandbox_ui.js": 380,
    "matter/sandbox_inspect.js": 250,
    "matter/sandbox.css": 200,
}
SANDBOX_JS = [name for name in SANDBOX_FILES if name.endswith(".js")]
FORBIDDEN_TOKENS = ("innerHTML", "outerHTML", "eval(", "http://", "https://")


def _read(name: str) -> str:
    return (WEB / name).read_text()


def test_sandbox_web_structure_line_limits_safety_and_3d_only() -> None:
    # New sandbox files exist (fails first, before the slice lands).
    for name in SANDBOX_FILES:
        assert (WEB / name).is_file(), name

    # Existing FRONTEND_FILES stay strictly under 400 lines, as today.
    for name in FRONTEND_FILES:
        path = WEB / name
        assert path.is_file(), name
        assert len(path.read_text().splitlines()) < 400, name

    # New files stay under their stricter brief caps.
    for name, cap in SANDBOX_FILES.items():
        assert len(_read(name).splitlines()) < cap, name

    sandbox_texts = {name: _read(name) for name in SANDBOX_FILES}
    sandbox_js_texts = {name: sandbox_texts[name] for name in SANDBOX_JS}
    combined_js = "\n".join(sandbox_js_texts.values())
    geom = sandbox_texts["matter/sandbox_geom3d.js"]
    user_input = sandbox_texts["matter/sandbox_input3d.js"]
    inspect = sandbox_texts["matter/sandbox_inspect.js"]
    css = sandbox_texts["matter/sandbox.css"]
    html = _read("matter_viewer.html")

    # 120-column limit on the new sandbox files and the touched HTML.
    # (main.js/geom3d.js carry pre-existing >120 lines and are excluded.)
    for name in [*SANDBOX_FILES, "matter_viewer.html"]:
        text = html if name == "matter_viewer.html" else sandbox_texts[name]
        for lineno, line in enumerate(text.splitlines(), start=1):
            assert len(line) <= 120, f"{name}:{lineno} exceeds 120 columns"

    # Safety tokens: zero in the new sandbox JS/CSS.
    for name, text in {**sandbox_js_texts, "matter/sandbox.css": css}.items():
        for forbidden in FORBIDDEN_TOKENS:
            assert forbidden not in text, f"{name}: {forbidden}"

    # HTML: no remote URLs, sandbox.css is linked, script srcs stay local.
    assert "http://" not in html
    assert "https://" not in html
    assert 'href="matter/sandbox.css"' in html
    for src in re.findall(r'<script[^>]*\bsrc="([^"]+)"', html):
        assert not src.startswith(("http://", "https://", "//")), src

    # CSS tokens only: no hex colors (comments stripped), var() present.
    css_without_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    assert not re.search(r"#[0-9a-fA-F]{3,8}(?![0-9a-zA-Z])", css_without_comments)
    assert "var(--" in css

    # Zero hardcoded catalog material names, quoted, in the sandbox JS.
    catalog_dir = Path(evolutionary_neural_networks.__file__).parent / "matter" / "catalog"
    chem = compile_catalog(catalog_dir)
    for material_name in chem.names:
        for quote in ('"', "'", "`"):
            assert f"{quote}{material_name}{quote}" not in combined_js, material_name

    # Geom markers: ray-pick mirror, ghost/box packing, cut + hidden + plane.
    for marker in (
        "export function pickVoxelWithFace",
        "export function packGhostInstances",
        "export function packSandboxVoxels",
        "cutX",
        "hiddenMaterials",
        "plane",
    ):
        assert marker in geom, marker

    # Input markers: Alt trackpad fallback, Shift invert, RMB split
    # (contextmenu suppression plus the DRAG_PX threshold), work-plane keys,
    # box drag-height, Esc cancel, and live ghost on pointermove.
    assert "Alt" in user_input or "altKey" in user_input
    for marker in (
        "shiftKey",
        "contextmenu",
        "DRAG_PX",
        "PageUp",
        "PageDown",
        "boxHeight",
        "Escape",
        "pointermove",
        "view3d",
    ):
        assert marker in user_input, marker

    # Work-plane state identifiers (input handling + toolbar index display).
    for marker in ("workPlane", "planeAxis", "planeIndex"):
        assert marker in combined_js, marker

    # Inspector endpoints.
    assert "/api/cell" in inspect
    assert "/api/agent_senses" in inspect

    # 3D-only editing: the input module listens on the 3D canvas (id
    # "view3d") and never references the read-only 2D side/top canvases.
    for forbidden in (
        "#side",
        "#top",
        'getElementById("side")',
        "getElementById('side')",
        'getElementById("top")',
        "getElementById('top')",
        '"sideCanvas"',
        "'sideCanvas'",
        '"topCanvas"',
        "'topCanvas'",
    ):
        assert forbidden not in user_input, forbidden


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_sandbox_js_node_check_if_available() -> None:
    node = shutil.which("node")
    assert node is not None
    for name in SANDBOX_JS:
        path = WEB / name
        assert path.is_file(), name
        result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, f"{name}: {result.stderr}"


def _top_level_css_rules(css: str) -> list[tuple[str, str]]:
    # Top-level rules only: @media blocks are skipped whole, so a rule
    # that exists only inside the narrow-viewport media query (the
    # outer .views already wraps there) cannot satisfy a desktop check.
    text = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    rules: list[tuple[str, str]] = []
    i = 0
    while i < len(text):
        brace = text.find("{", i)
        if brace == -1:
            break
        selector = " ".join(text[i:brace].split())
        depth = 1
        j = brace + 1
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        body = " ".join(text[brace + 1 : j - 1].split())
        if not selector.startswith("@"):
            for part in selector.split(","):
                rules.append((part.strip(), body))
        i = j
    return rules


def test_sandbox_outer_views_wraps_so_dock_sits_beside_canvas() -> None:
    # Mail 239, measured in Chrome: the aside and dock are children of
    # the OUTER .views (the unclosed div in matter_viewer.html), not
    # of main, so that outer container is the operative flex box.
    # With flex-wrap: nowrap there, the aside's 100% basis cannot wrap
    # and steals width from the canvas (244px at 1282px viewport).
    # The fix is sandbox-scoped only: outer wraps, inner views take
    # the leftover row space, dock is next, aside wraps full-width.
    rules = dict(_top_level_css_rules(_read("matter/sandbox.css")))

    outer = rules.get("body.sandbox-mode main > .views", "")
    assert "flex-wrap: wrap" in outer, outer
    assert "flex-wrap: nowrap" not in outer, outer

    inner = rules.get("body.sandbox-mode main > .views > .views", "")
    assert "flex: 1 1 0" in inner, inner
    assert "min-width: 0" in inner, inner
    assert "order: 1" in inner, inner

    dock = rules.get("#sandbox-dock", "")
    assert "order: 2" in dock, dock
    assert "flex: 0 0 360px" in dock, dock

    aside = rules.get("body.sandbox-mode aside", "")
    assert "order: 3" in aside, aside
    assert "flex: 1 0 100%" in aside, aside


# Pinned identifiers for the slice-4 implementer, grouped for the report:
# - geom3d: pickVoxelWithFace, packGhostInstances, packSandboxVoxels,
#   cutX, hiddenMaterials, plane
# - input3d: shiftKey, Alt-or-altKey, contextmenu, DRAG_PX, PageUp,
#   PageDown, boxHeight, Escape, pointermove, view3d
# - combined sandbox JS: workPlane, planeAxis, planeIndex
# - inspect: /api/cell, /api/agent_senses
# - html: href="matter/sandbox.css"
PINNED_MARKERS = (
    "pickVoxelWithFace",
    "packGhostInstances",
    "packSandboxVoxels",
    "cutX",
    "hiddenMaterials",
    "plane",
    "shiftKey",
    "Alt",
    "contextmenu",
    "DRAG_PX",
    "PageUp",
    "PageDown",
    "boxHeight",
    "Escape",
    "pointermove",
    "view3d",
    "workPlane",
    "planeAxis",
    "planeIndex",
    "/api/cell",
    "/api/agent_senses",
    'href="matter/sandbox.css"',
)
