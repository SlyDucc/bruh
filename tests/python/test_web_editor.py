"""The world editor frontend (ADR 0008 section 6, slice 1): module presence and the branch contract.

The editor is browser JavaScript with no test runner in this repo, so these checks pin the
contract the backend slice must keep matching: the edit-kind names, the three branch routes,
textContent-only DOM writes, and no manual agent steering control.
"""

import re

from evolutionary_neural_networks.dashboard import server as server_module

EDITOR = server_module.STATIC_DIR / "replay" / "editor"


def _all_editor() -> str:
    return "".join(path.read_text() for path in sorted(EDITOR.glob("editor*.js")))


def _all_replay() -> str:
    return "".join(path.read_text() for path in sorted((server_module.STATIC_DIR / "replay").glob("*.js")))


KINDS = {"food", "erase", "agent_move", "agent_delete", "agent_energy", "agent_add", "ablation"}


def test_editor_modules_exist() -> None:
    for name in ("edits.js", "editor.js", "mount.js", "index.js"):
        assert (EDITOR / name).is_file(), name
    edits = (EDITOR / "edits.js").read_text()
    for kind in KINDS:
        assert f'"{kind}"' in edits, kind
    # If bench/edits.py is present (backend slice merged), every slice-1 frontend kind must be a
    # backend kind. Step 7 extends the backend with more kinds (poison, water, patch, predator, rules),
    # whose frontend lives in edits2.js, so equality no longer holds; the slice-1 kinds must still match.
    backend = server_module.STATIC_DIR.parents[0] / "bench" / "edits.py"
    if backend.is_file():
        from evolutionary_neural_networks.bench.edits import KINDS as BACKEND_KINDS

        assert KINDS <= BACKEND_KINDS


def test_editor_uses_branch_routes_and_text_content() -> None:
    editor = _all_editor()
    mount = (EDITOR / "mount.js").read_text()
    for route in ("/replays/", "/branch", "/branches/", "/control", "/state"):
        assert route in editor, route
    assert '"apply_edits"' in editor
    assert "enn:branch-ready" in editor
    assert "branches/${encodeURIComponent(id)}/data" in mount
    # No innerHTML writes anywhere in the editor: data reaches the DOM through textContent only.
    for source in (editor, mount, (EDITOR / "edits.js").read_text()):
        assert not re.search(r"\.innerHTML\s*=", source)
    assert "textContent" in editor
    # No manual steering: the editor never sends agent actions, only world edits.
    assert not re.search(r"kind:\s*\"(steer|action|move_agent)\"", editor)


def test_editor_is_mounted_in_the_replay_view() -> None:
    replay = _all_replay()
    assert 'from "./editor/mount.js"' in replay
    assert "mountReplayEditor" in replay
    assert 'id="replayBranch"' in replay
    # The button sits in the timeline row next to the scrubber and follows the current step.
    assert replay.index('id="replayBranch"') > replay.index('id="replayScrub"')
    assert "Branch from step" in replay
    assert "els.branch.textContent" in replay
    # The mount passes the replay view's real internals so the editor shares the map canvas.
    for needle in ("detail", "ctx", "els", "pause", "togglePlay", "setStep", "applyReplay", "loadData"):
        assert needle in replay, needle
    assert "mapContainer" in replay
    assert "branchId" in replay


def test_branch_load_prefers_state_arrays() -> None:
    mount = (EDITOR / "mount.js").read_text()
    editor = _all_editor()
    for source in (mount, editor):
        assert "/state" in source
        # The branch state endpoint is tried before the data-endpoint fallbacks.
        assert source.index("/state") < source.rindex("/data")
    # Shape-only state payloads (arrays of shape numbers) must not be applied as a recording.
    assert "hasNestedArrays" in mount and "hasNestedArrays" in editor


def test_editor_rail_and_active_tool_panel() -> None:
    editor = _all_editor()
    assert "aria-pressed" in editor
    assert "short" in editor
    # Only the active tool's options show; the branch controls stay available.
    for needle in (
        "brushSection.hidden",
        "foodSection.hidden",
        "agentSection.hidden",
        "ablationSection.hidden",
        "energyRow.hidden",
        "rankRow.hidden",
    ):
        assert needle in editor, needle
    css = (server_module.STATIC_DIR / "css" / "dashboard.css").read_text()
    editor_css = css[css.index("/* World editor") :]
    assert ".editor-tool" in editor_css
    assert "min-height: calc(var(--space-6) + var(--space-2))" in editor_css  # 40px tool rows
    assert 'aria-pressed="true"' in editor_css
    assert "border-left: 2px solid var(--text)" in editor_css
    assert "background: var(--surface-subtle)" in editor_css
    # The replay media query is closed before the editor styles, so they apply at desktop width.
    head = css[: css.index("/* World editor")].rstrip()
    assert head.endswith("}")


def test_pending_edits_use_edit_tokens_not_series_or_status() -> None:
    tokens = (server_module.STATIC_DIR / "css" / "tokens.css").read_text()
    assert tokens.count("--edit-food:") == 3
    assert tokens.count("--edit-erase:") == 3
    assert "--edit-food: #3e9b5f" in tokens
    assert "--edit-erase: #8a6d3b" in tokens
    assert "--edit-food: #69db8f" in tokens
    assert "--edit-erase: #c9a86a" in tokens
    editor = _all_editor()
    assert 'cssVar("--edit-food")' in editor
    assert 'cssVar("--edit-erase")' in editor
    assert 'cssVar("--accent")' not in editor
    assert 'cssVar("--status-critical")' not in editor
    assert "setLineDash" in editor
    assert "0.15" in editor


def test_editor_rows_and_queued_grid_gaps() -> None:
    editor = _all_editor()
    assert "editor-branch-actions" in editor
    assert "editor-ablation-checks" in editor
    css = (server_module.STATIC_DIR / "css" / "dashboard.css").read_text()
    editor_css = css[css.index("/* World editor") :]
    assert ".editor-editrow" in editor_css
    assert "grid-template-columns: 1fr auto" in editor_css
    assert "justify-self: end" in editor_css


def test_editor_surface_and_compare_stats() -> None:
    harness = (EDITOR / "harness.html").read_text()
    assert "var(--surface-subtle)" in harness
    assert "#f4f4f4" not in harness
    editor = _all_editor()
    assert "#f4f4f4" not in editor
    # Parent vs branch stats at the current step, computed from the replay arrays.
    assert "editor-compare" in editor
    assert "Parent" in editor and "Branch" in editor
    assert "foodTotal" in editor
    assert "refreshCompare" in editor


def test_editor_css_uses_tokens() -> None:
    css = (server_module.STATIC_DIR / "css" / "dashboard.css").read_text()
    editor_css = css[css.index("/* World editor") :]
    assert ".editor-mapwrap" in editor_css and ".editor-preview" in editor_css
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", editor_css)
    assert not re.search(r"font(?:-size)?:[^;]*\d+px", editor_css)
    assert "box-shadow" not in editor_css
