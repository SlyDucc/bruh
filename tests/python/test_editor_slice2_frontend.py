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
    assert '{ step, kind: "patch_move", from:' in src
    assert '{ step, kind: "patch_add", cell:' in src
    assert '{ step, kind: "patch_delete", cell:' in src
    assert '{ step, kind: "predator_add", cell:' in src
    assert '{ step, kind: "predator_move", predator, cell:' in src
    assert '{ step, kind: "predator_delete", predator }' in src
    assert '{ step, kind: "rules", rules }' in src
    assert "{ seed: Number(seed), map }" in src
    assert "{ name: String(name), step, branch_id:" in src


def test_visibility_gating() -> None:
    src = _read(TOOLS2)
    assert "hasFoodCues(replay)" in src
    assert "slice2ToolsFor" in src
    edits = _read(EDITS2)
    assert '"FOOD_CUES"' in edits
    assert '"FOOD_PATCHES"' in edits
    # Rules panel inputs come only from meta.rules keys.
    assert "ruleKeys(r)" in src
    assert "input.dataset.ruleKey = key" in src


def test_api_paths_and_no_innerhtml() -> None:
    tools = _read(TOOLS2)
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
    assert '"modified rules"' in edits
    tools = _read(TOOLS2)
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
    src = _read(TOOLS2)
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


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_modules_parse_with_node() -> None:
    for path in (EDITS2, TOOLS2, COMPARE):
        proc = subprocess.run(
            ["node", "--check", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{path}: {proc.stderr}"
