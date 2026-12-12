"""Static contract tests for the slice-2 world-editor frontend (ADR 0008 section 6, step 7).

The builders are pure JS; without a JS runtime in the test env these tests pin the
file-level contract the backend and the replay view rely on: edit kinds and shapes,
visibility gating, API paths, the modified-rules label, and the compare stats. The
harness page (web/replay/editor/harness2.html) exercises the same code in a browser.
"""

import pathlib
import re
import shutil
import subprocess

import pytest

WEB = pathlib.Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "web"
EDITS2 = WEB / "replay" / "editor" / "edits2.js"
TOOLS2 = WEB / "replay" / "editor" / "tools2.js"
COMPARE = WEB / "replay" / "compare-branch.js"
CSS = WEB / "css" / "dashboard.css"
TOKENS = WEB / "css" / "tokens.css"
MOUNT = WEB / "replay" / "editor" / "mount.js"
REPLAY = WEB / "replay" / "replay.js"
MAP = WEB / "replay" / "map.js"
HARNESS2 = WEB / "replay" / "editor" / "harness2.html"


def _glob_text(pattern: str) -> str:
    return "".join(path.read_text(encoding="utf-8") for path in sorted(WEB.glob(pattern)))


def _read(path: pathlib.Path) -> str:
    assert path.is_file(), f"missing {path}"
    return path.read_text(encoding="utf-8")


def test_slice2_edit_kinds_and_builders() -> None:
    src = _read(EDITS2)
    assert '"poison", "water", "land"' in src
    assert '"patch_move", "patch_add", "patch_delete"' in src
    assert '"predator_add", "predator_move", "predator_delete"' in src
    for fn in (
        "poisonEdit",
        "waterEdit",
        "landEdit",
        "patchMoveEdit",
        "patchAddEdit",
        "patchDeleteEdit",
        "predatorAddEdit",
        "predatorMoveEdit",
        "predatorDeleteEdit",
        "rulesEdit",
        "newArenaRequest",
        "saveMapRequest",
    ):
        assert f"export function {fn}" in src, fn
    # Rules edits carry only changed keys present in meta.rules.
    assert "!(key in currentRules)" in src
    assert "currentRules[key] === value" in src


def test_slice2_final_shapes_pinned() -> None:
    src = _read(EDITS2)
    assert '{ step, kind: "poison", cells:' in src
    assert '{ step, kind: "water", cells:' in src
    assert '{ step, kind: "land", cells:' in src
    assert '{ step, kind: "patch_move", patch, cell:' in src
    assert '{ step, kind: "patch_add", cell:' in src
    assert '{ step, kind: "patch_delete", patch }' in src
    assert '{ step, kind: "predator_add", cell:' in src
    assert '{ step, kind: "predator_move", predator, cell:' in src
    assert '{ step, kind: "predator_delete", predator }' in src
    assert '{ step, kind: "rules", changes }' in src
    # The step-0 map goes out as the plain string Replays.create_branch0 takes.
    assert 'map: mapKind === "saved" ? String(mapName) : mapKind' in src
    assert "{ seed: Number(seed), map:" in src
    assert "{ name: String(name), step, branch_id:" in src


def test_visibility_gating() -> None:
    src = _glob_text("replay/editor/tools2*.js")
    assert "hasFoodCues(replay)" in src
    assert "slice2ToolsFor" in src
    edits = _read(EDITS2)
    assert '"FOOD_CUES"' in edits
    assert '"FOOD_PATCHES"' in edits
    # Rules panel inputs come only from meta.rules keys.
    assert "ruleKeys(r)" in src
    assert "input.dataset.ruleKey = key" in src


def test_api_paths_and_no_innerhtml() -> None:
    tools = _glob_text("replay/editor/tools2*.js")
    assert "/branches/${encodeURIComponent(branchId)}/control" in tools or "/control" in tools
    assert "apply_edits" in tools
    assert "/replays/${encodeURIComponent(replayName)}/branch" in tools or "/branch`" in tools
    assert "/branches`" in tools  # POST /api/runs/{run}/branches (new arena)
    assert "/maps`" in tools  # POST /api/runs/{run}/maps (save map)
    for src in (_read(EDITS2), tools, _read(COMPARE)):
        assert not re.search(r"\.innerHTML\s*=", src)


def test_modified_rules_label() -> None:
    edits = _read(EDITS2)
    assert "record.modified_rules === true" in edits
    assert '"Modified rules"' in edits
    tools = _glob_text("replay/editor/tools2*.js")
    assert "modifiedLabel" in tools and "isModifiedRules" in tools
    compare = _read(COMPARE)
    assert "modifiedRulesLabel(record)" in compare


def test_compare_stats_from_arrays() -> None:
    src = _read(COMPARE)
    assert "export function statsAt" in src
    assert "export function finalStats" in src
    assert '"foodTotal"' in src
    assert '"alive"' in src
    assert "Load parent in replay view" in src
    assert "Load branch in replay view" in src
    assert "your" not in src  # no stray placeholder text


def test_tools2_destroy_restores_host_canvas() -> None:
    src = _glob_text("replay/editor/tools2*.js")
    assert "canvasParent" in src and "canvasNext" in src
    destroy = src.split("destroy() {", 1)[1]
    assert "insertBefore(canvas" in destroy or "appendChild(canvas)" in destroy
    assert "box.remove()" in destroy


def test_compare_scout_ring_uses_payload_scout() -> None:
    src = _read(COMPARE)
    assert "payload.scout_sample ?? meta.scout_agent" in src
    assert "a === 0" not in src


def test_css_additions_use_tokens_only() -> None:
    css = _read(CSS)
    marker = "World-editor slice 2"
    assert marker in css
    block = css.split(marker, 1)[1]
    assert ".editor2" in block and ".branch-compare" in block
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", block), "hex literal in slice-2 CSS"
    assert "var(--text-sm)" in block and "var(--space-" in block


def test_terrain_water_token_is_not_a_series_color() -> None:
    css = _read(TOKENS)
    assert "--terrain-water: #7aa7c7;" in css  # light
    assert css.count("--terrain-water: #3d5a73;") == 2  # dark (media + data-theme)
    assert "#7aa7c7" not in ("#2456c8", "#6ea0ff")  # never the series-0 blues


def test_no_slice2_word_in_ui_text() -> None:
    for label, src in (
        ("tools2", _glob_text("replay/editor/tools2*.js")),
        ("replay", _glob_text("replay/*.js")),
        ("harness2", _read(HARNESS2)),
    ):
        assert "slice-2" not in src, label
        assert "slice 2" not in src, label
    tools = _glob_text("replay/editor/tools2*.js")
    assert '"Queued edits"' in tools
    assert '"No edits queued."' in tools
    assert "<h3>Arena replay</h3>" in _read(HARNESS2)


def test_mounts_editor_and_terrain_tools_in_replay_card() -> None:
    mount = _read(MOUNT)
    assert "createSlice2Tools" in mount and "skipCanvasWrap: true" in mount
    assert "editor.slice2 = slice2" in mount
    replay = _glob_text("replay/*.js")
    assert "mountReplayEditor({" in replay
    assert 'id="replayEditorHost"' in replay
    assert 'id="replayCompare"' in replay and "openBranchCompare(els.compareHost" in replay
    assert 'id="replayModifiedRules"' in replay and ">Modified rules</span>" in replay
    for label in ("water", "poison", "food patch", "predator", "agent"):
        assert f">{label}</span>" in replay or f">{label}<" in replay, label


def test_predators_are_text_outline_triangles() -> None:
    tools = _glob_text("replay/editor/tools2*.js")
    assert "ctx.strokeStyle = textColor" in tools
    assert 'cssVar("--status-critical")' in tools  # poison glyph only
    assert _read(COMPARE).count("status-critical") == 0
    map_js = _read(MAP)
    assert 'ctx.strokeStyle = cssVar("--text")' in map_js
    assert 'ctx.fillStyle = cssVar("--status-critical")' not in map_js


def test_rules_panel_human_labels_and_current_values() -> None:
    edits = _read(EDITS2)
    for label in ("Food cue polarity", "Food spawn rate (per step)", "Food decay (per step)", "Message cost"):
        assert label in edits, label
    tools = _glob_text("replay/editor/tools2*.js")
    assert 'key === "cue_polarity"' in tools  # a select, not a number input
    assert "current: ${String(current[key])}" in tools
    assert 'input.step = key === "message_cost" ? "0.01" : "0.001"' in tools
    assert "edit.changes" in tools


def test_editor_mounts_exactly_once_per_replay_card() -> None:
    """One editor per replay card (PR7 re-review): mount.js registers the host and returns
    the existing editor on a second mount, and replay.js keeps a single editor source."""
    mount = _read(MOUNT)
    assert "mountedEditors.has(guardEl)" in mount
    assert 'guardEl.dataset.mountedEditor = "1"' in mount
    assert "mountedEditors.delete(guardEl)" in mount  # destroy releases the host
    replay = _glob_text("replay/*.js")
    assert "let editor = null" not in replay
    assert "if (!ctx.editor)" in replay
    assert "ctx.editor = mountReplayEditor" in replay


def test_modified_rules_badge_hidden_and_evidence_based() -> None:
    """The badge obeys hidden (.badge display must not override it), and the label needs
    evidence: a queued or applied rules edit with non-empty changes, or a water edit."""
    assert ".badge[hidden] { display: none; }" in _read(CSS)
    edits = _read(EDITS2)
    assert "Object.keys(e.changes).length > 0" in edits
    tools = _glob_text("replay/editor/tools2*.js")
    assert "queuedRules" in tools
    assert "meta.rules is empty" not in tools
    assert "No editable rules in this arena." in tools


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_modules_parse_with_node() -> None:
    paths = [
        EDITS2,
        COMPARE,
        MOUNT,
        MAP,
        *sorted(WEB.glob("replay/editor/tools2*.js")),
        *sorted(WEB.glob("replay/*.js")),
    ]
    for path in paths:
        proc = subprocess.run(
            ["node", "--check", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{path}: {proc.stderr}"


def test_single_combined_editor_one_rail_one_queue_one_apply() -> None:
    """One editor in the replay card (PR7 round-3 blocker): mount.js builds a single
    editor, the terrain tools join its rail/panel and shared queue, Apply is the
    editor's one apply path, and replay.js mounts only from the Branch button (no
    auto-mount on replay load, no second toggle target)."""
    mount = _read(MOUNT)
    tools = _glob_text("replay/editor/tools2*.js")
    editor = _glob_text("replay/editor/*.js")
    replay = _glob_text("replay/*.js")
    # Single mount call sites.
    assert mount.count("export function mountReplayEditor") == 1
    assert mount.count("createEditor(") == 1
    assert mount.count("createSlice2Tools(") == 1
    assert replay.count("mountReplayEditor({") == 1
    # The terrain tools join the one editor's rail and panel.
    assert "combinedRail: editor.rail" in mount
    assert "combinedPanel: editor.panel" in mount
    assert "host.combinedRail" in tools
    assert "host.combinedPanel" in tools
    assert "rail: toolsEl" in editor
    # One shared queue for every edit kind.
    assert "host.sharedQueue = sharedQueue" in mount
    assert "host.sharedQueue || new EditQueue()" in editor
    assert "combined ? host.sharedQueue : new EditQueue2()" in tools
    # One Apply: the slice-2 apply path delegates to the editor's.
    assert "combinedApply: () => editor.applyEdits()" in mount
    assert "host.combinedApply()" in tools
    # No auto-mount in applyReplay and no stray second editor variable: the Branch
    # button is the only mount/toggle site, so nothing can hide half the editor.
    assert "if (!ctx.editor && els.editorHost" not in replay
    assert "let editor = null" not in replay
    assert "ctx.editor.element.hidden = !ctx.editor.element.hidden" in replay
