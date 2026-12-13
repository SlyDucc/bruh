"""Dashboard stylesheet, theme, and page token tests."""

import re
import threading

import pytest
from dashboard_helpers import _get_raw, _make_project

from evolutionary_neural_networks.dashboard import server as server_module
from evolutionary_neural_networks.dashboard.experiments import Experiments
from evolutionary_neural_networks.dashboard.runs import Runs
from evolutionary_neural_networks.dashboard.server import DashboardServer


@pytest.fixture
def project(tmp_path):
    return _make_project(tmp_path)


def _check_token_values(tokens) -> None:
    # The two surfaces, the 8 series slots, and the 4 status colors exist in light and in both dark selectors.
    assert tokens.count("--surface: #ffffff") == 1
    assert tokens.count("--surface: #191919") == 2
    for i in range(8):
        assert tokens.count(f"--s{i}:") == 3, i
    for name in ("good", "warning", "serious", "critical"):
        assert tokens.count(f"--status-{name}:") == 3, name
    for name in (
        "--text-xs: 12px",
        "--text-sm: 13px",
        "--text-base: 15px",
        "--text-lg: 20px",
        "--text-xl: 32px",
        "--weight-regular: 400",
        "--weight-heading: 600",
        "--space-1: 4px",
        "--space-6: 32px",
        "--radius-control: 6px",
        "--radius-panel: 8px",
    ):
        assert name in tokens, name
    assert "@media (prefers-color-scheme: dark)" in tokens
    assert ':root:not([data-theme="light"])' in tokens
    assert ':root[data-theme="dark"]' in tokens
    # --accent is neutral ink in every theme block, never the series-0 value.
    for sel in (":root {", ':root:not([data-theme="light"]) {', ':root[data-theme="dark"] {'):
        body = tokens.split(sel, 1)[1].split("}", 1)[0]
        accent = re.search(r"--accent: (#[0-9a-f]+)", body).group(1)  # type: ignore[union-attr]
        s0 = re.search(r"--s0: (#[0-9a-f]+)", body).group(1)  # type: ignore[union-attr]
        assert accent != s0, sel
    assert "--header-height: 48px" in tokens and "--header-height: 47px" not in tokens


def _check_dashboard_css(dashboard, static) -> None:
    # dashboard.css uses tokens only: no literal colors, no literal font sizes, no shadow decoration.
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", dashboard)
    assert not re.search(r"font(?:-size)?:[^;]*\d+px", dashboard)
    assert "box-shadow" not in dashboard
    # PR1 review fixes: 390px overflow, borderless sections, hierarchy, ink accent, status shapes, dense sidebar.
    assert "minmax(0, 1fr)" in dashboard
    assert "aside, main { min-width: 0; }" in dashboard
    assert "header { flex-wrap: wrap; }" in dashboard
    assert ".row > input { flex: 1 1 6rem; min-width: 0; }" in dashboard
    for block in (".card {", ".chart {"):
        body = dashboard.split(block, 1)[1].split("}", 1)[0]
        assert "border:" not in body and "border-radius" not in body, block
    assert ".card h3" in dashboard and "border-top: 1px solid var(--line)" in dashboard
    assert ".card:first-of-type h3 { border-top: 0; padding-top: 0; }" in dashboard
    assert "details.card" in dashboard
    assert ".card h3.run-title { font-size: var(--text-lg); }" in dashboard
    assert "run-title" in (static / "kinds" / "es.js").read_text()
    assert "run-title" in (static / "kinds" / "train.js").read_text()
    assert "header h1 { font-size: var(--text-sm); color: var(--muted);" in dashboard
    assert ".progress > div { height: 100%; background: var(--muted); }" in dashboard
    assert re.search(r"\.dot\.finished \{[^}]*background: transparent; border: 2px solid var\(--muted\)", dashboard)
    assert re.search(r"\.dot\.stopped \{[^}]*border-radius: 0", dashboard)
    assert "clip-path: polygon(50% 0, 100% 100%, 0 100%)" in dashboard
    assert ".badge.finished { color: var(--muted); }" in dashboard


def _check_page_theme(page, static) -> None:
    # The page loads tokens before the stylesheet, restores the saved theme before both, and has the toggle.
    assert page.index("css/tokens.css") < page.index("css/dashboard.css")
    assert page.index("localStorage.getItem") < page.index("css/tokens.css")
    assert "enn-dashboard-theme" in page
    assert 'id="themeToggle"' in page
    # The series helper wraps at the 8 slots, and the toggle module persists under the same storage key.
    assert "i % 8" in (static / "dom.js").read_text()
    theme = (static / "theme.js").read_text()
    assert "enn-dashboard-theme" in theme and "initThemeToggle" in theme
    # Theme toggle is a 3-state cycle; the system state clears the saved key.
    assert "Theme: ${mode()}" in theme and "removeItem(KEY)" in theme
    assert 'system: "light", light: "dark", dark: "system"' in theme
    # Sidebar: short numeric score on the title line, brains in the tooltip, one-line sub.
    sidebar = (static / "sidebar.js").read_text()
    assert "item-score" in sidebar and "run-name" in sidebar
    assert "` · skill" not in sidebar
    assert "toFixed(2)" in (static / "kinds" / "es.js").read_text()
    assert "toFixed(2)" in (static / "kinds" / "train.js").read_text()
    assert "humanize(k)" in (static / "kinds" / "es.js").read_text()


def _check_stylesheet_served(project) -> None:
    # The server serves the new stylesheet as CSS.
    runs = Runs(project / "runs", project, python=str(project / "fake-python"))
    server = DashboardServer(("127.0.0.1", 0), project, runs, Experiments(project / "experiments"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        status, content_type, body = _get_raw(port, "/css/tokens.css")
        assert (status, content_type) == (200, "text/css; charset=utf-8")
        assert b"--s7:" in body and b"--surface: #191919" in body
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_visual_tokens(project) -> None:
    static = server_module.STATIC_DIR
    tokens = (static / "css" / "tokens.css").read_text()
    dashboard = (static / "css" / "dashboard.css").read_text()
    page = (static / "index.html").read_text()
    _check_token_values(tokens)
    _check_dashboard_css(dashboard, static)
    _check_page_theme(page, static)
    _check_stylesheet_served(project)


def test_summary_tiles_review_fixes(project) -> None:
    # The JavaScript has no test runner here, so pin the review fixes as text checks on the sources.
    static = server_module.STATIC_DIR
    es = "".join(path.read_text() for path in sorted((static / "kinds").glob("es*.js")))
    train = (static / "kinds" / "train.js").read_text()
    tiles = (static / "tiles.js").read_text()
    css = (static / "css" / "dashboard.css").read_text()
    # 1: the ablation reaches the ES social tile; an absent one is a quiet dash, never a claim.
    assert "d.ablation" in es and "ablation not loaded" in es and "ablation of gen" in es
    assert "no ablation yet" not in es and "no ablation yet" not in train
    # 2: trainer tiles apply to trainers, and no raw field names reach tile text.
    for label in ('"Agents alive"', '"Food per agent"', '"Speed"'):
        assert label in train, label
    assert (
        'label: "Training fitness"' not in train
        and 'label: "Network"' not in train
        and 'label: "Social effect"' not in train
    )
    assert "fitness_max" not in train
    assert "no network size in bench rows" not in es + train
    assert "no fitness_max in metric rows" not in train
    # 3: value/unit split, no wrapping values, compact step counts.
    assert "tile-unit" in tiles and ".tile-unit" in css
    assert "white-space: nowrap" in css and "text-overflow: ellipsis" in css
    # Long values (the social-effect drops) wrap in full instead of truncating at desktop width.
    assert "tile-long" in tiles and "valueText.length > 18" in tiles
    assert ".tile-value.tile-long" in css and "white-space: normal" in css and "text-overflow: clip" in css
    assert "fmtCompact" in es and "fmtCompact" in train and '"synapses"' in es
    # 4: the tile row aligns with the cards around it.
    assert "padding: 0 var(--space-4)" in css
    # 5: progress lives only in the tiles.
    assert "runProg" not in es and "runProg" not in train
    assert "generation ${fmtNum(d.step)}" not in es and "step ${fmtNum(d.step)}" not in train
    # 6: the random reference comes from the server detail, not a bench import in the server.
    assert "d.random_food" in es
    # 7: muted empty values, no injected fallback CSS, signed minus, 1.5px sparkline with a last-point dot.
    assert "\u2212" in es and "fmtSigned" in es and "fmtSigned" in train
    assert "tile-value empty" in tiles and ".tile-value.empty" in css
    assert "FALLBACK_CSS" not in tiles and "ensureTileStyle" not in tiles
    assert "lineWidth = 1.5" in tiles and ".arc(" in tiles
    # 8: raced ES runs carry a seed-racing tile with stage counts and means (mail 073 follow-up).
    assert '"Seed racing"' in es and "stage1_mean" in es and "stage2_mean" in es
    assert "stage1_seeds" in es and "stage2_seeds" in es and "race_kept" in es


def test_dashboard_refuses_other_addresses(project) -> None:
    with pytest.raises(ValueError, match="localhost"):
        DashboardServer(("0.0.0.0", 0), project, Runs(project / "runs", project), Experiments(project / "e"))
