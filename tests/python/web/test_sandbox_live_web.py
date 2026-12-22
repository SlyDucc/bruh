"""Static markup and safety-token contract checks for the live sandbox playbar."""

import re
from pathlib import Path

import evolutionary_neural_networks
from evolutionary_neural_networks.matter.chemistry import compile_catalog

REPO = Path(__file__).resolve().parents[3]
WEB = Path(evolutionary_neural_networks.__file__).parent / "web"
PACKAGE = Path(evolutionary_neural_networks.__file__).parent

# 120-column scope mirrors test_sandbox_web.py: the sandbox files and the
# touched HTML/CSS, plus the new modules. main.js/geom3d.js/view3d.js carry
# pre-existing over-long lines and stay out of this check, as there today.
COLUMN_FILES = [
    "matter_viewer.html",
    "matter/viewer.css",
    "matter/sandbox/sandbox.css",
    "matter/sandbox/edits.js",
    "matter/sandbox/geom3d.js",
    "matter/sandbox/input3d.js",
    "matter/sandbox/ui.js",
    "matter/sandbox/inspect.js",
    "matter/view3d/color.js",
    "matter/view3d/markers.js",
    "matter/view3d/math.js",
    "matter/playbar.js",
    "matter/playbar_controller.js",
    "matter/sandbox/live.js",
    "matter/sandbox/live_preview.js",
]

FORBIDDEN_TOKENS = ("innerHTML", "outerHTML", "eval(", "http://", "https://")
PLAYBAR_IDS = ("pause", "step", "reset", "speed", "spt", "seed", "perf-toggle")
# Quoted catalog names that legitimately appear in sandbox/sim.py as a
# pass name ("fire") and a field key ("seed"), not as material references.
SIM_NAME_COLLISIONS = {"fire", "seed"}


def _read(name: str) -> str:
    return (WEB / name).read_text()


def _css_rules(css: str) -> list[tuple[str, str]]:
    text = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    return [(m.group(1).strip(), m.group(2)) for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", text)]


def _assert_playbar_markup(html: str) -> None:
    """#playbar sits in #panel3d with every control; header keeps none."""
    for name in (
        "matter/playbar.js",
        "matter/playbar_controller.js",
        "matter/sandbox/live.js",
        "matter/sandbox/live_preview.js",
    ):
        assert (WEB / name).is_file(), name
    panel_start = html.index('id="panel3d"')
    panel = html[panel_start : html.index("</section>", panel_start)]
    playbar_at = panel.index('id="playbar"')
    assert playbar_at > panel.index('id="view3d"')
    assert re.search(r'<div id="playbar"[^>]*role="toolbar"', panel)
    playbar = panel[playbar_at:]
    for element_id in PLAYBAR_IDS:
        assert f'id="{element_id}"' in playbar, element_id
        assert html.count(f'id="{element_id}"') == 1, element_id
    assert "play-primary" in playbar
    assert '<div id="compile-banner"' in panel
    assert '<div id="perf-panel"' in panel
    header = html[html.index("<header>") : html.index("</header>")]
    for element_id in PLAYBAR_IDS:
        assert f'id="{element_id}"' not in header, element_id


def _assert_playbar_hit_targets() -> None:
    """Playbar hit targets are at least 40px tall."""
    rules = [b for s, b in _css_rules(_read("matter/viewer.css")) if ".playbar" in s]
    assert rules, "no .playbar rule in viewer.css"
    assert any(re.search(r"min-height:\s*40px", b) for b in rules), rules


def _assert_column_limit() -> None:
    """120-column limit on the touched files (see COLUMN_FILES note)."""
    for name in COLUMN_FILES:
        for lineno, line in enumerate(_read(name).splitlines(), start=1):
            assert len(line) <= 120, f"{name}:{lineno} exceeds 120 columns"


def _assert_forbidden_tokens(html: str) -> None:
    """Zero safety-forbidden tokens in every matter JS module and the page."""
    for path in sorted((WEB / "matter").rglob("*.js")):
        text = path.read_text()
        for forbidden in FORBIDDEN_TOKENS:
            assert forbidden not in text, f"{path.name}: {forbidden}"
    assert "http://" not in html and "https://" not in html


def _assert_no_hex_colors() -> None:
    """CSS tokens only: no hex colors in the CSS files or the new JS modules."""
    for name in (
        "matter/viewer.css",
        "matter/sandbox/sandbox.css",
        "matter/playbar_controller.js",
        "matter/sandbox/live_preview.js",
    ):
        without_comments = re.sub(r"/\*.*?\*/", "", _read(name), flags=re.DOTALL)
        assert not re.search(r"#[0-9a-fA-F]{3,8}(?![0-9a-zA-Z])", without_comments), name


def _assert_no_catalog_material_names() -> None:
    """Zero hardcoded catalog material names, quoted, in the frontend and viewer Python scope."""
    chem = compile_catalog()
    quoted_scopes = [
        (n, _read(n), set())
        for n in (
            "matter/playbar.js",
            "matter/playbar_controller.js",
            "matter/sandbox/live.js",
            "matter/sandbox/live_preview.js",
        )
    ]
    device = PACKAGE / "viewer" / "device.py"
    if device.is_file():
        quoted_scopes.append(("viewer/device.py", device.read_text(), set()))
    for name in ("viewer/sandbox/sim.py", "viewer/sandbox/state.py", "viewer/sandbox/view.py"):
        quoted_scopes.append((name, (PACKAGE / name).read_text(), SIM_NAME_COLLISIONS))
    for name in ("viewer/sandbox/runner.py", "viewer/sandbox/brain_runner.py", "viewer/sandbox/loop.py"):
        quoted_scopes.append((name, (PACKAGE / name).read_text(), set()))
    for scope_name, text, allowed in quoted_scopes:
        for material_name in chem.names:
            if material_name in allowed:
                continue
            for quote in ('"', "'", "`"):
                assert f"{quote}{material_name}{quote}" not in text, f"{scope_name}: {material_name}"


def test_playbar_markup_and_bottom_position_in_panel3d() -> None:
    html = _read("matter_viewer.html")
    _assert_playbar_markup(html)
    _assert_playbar_hit_targets()
    _assert_column_limit()
    _assert_forbidden_tokens(html)
    _assert_no_hex_colors()
    _assert_no_catalog_material_names()
