"""Contract-first checks for the live sandbox playbar (brief 273 sections 1.3, 1.4, 3.3).

Written failing-first on base af47540: ``playbar.js``/``sandbox_live.js`` and
the ``#playbar`` markup do not exist yet, and ``main.js`` is still pumped
through the old header controls. Every test here must fail on base for that
reason (missing contract behaviour), then pass once slices 4A/4B land.

Conventions mirror test_sandbox_web.py and test_matter_viewer_web.py: strict
``< cap`` line counts, forbidden-token scan over ``web/matter/*.js``, hex
colors rejected in the two CSS files (comments stripped), and quoted
catalog material names rejected in the new frontend modules. Per the brief
task for this slice, ``main.js`` is asserted against the strict ``< 400``
cap here; the ``<= 340`` slim-down in brief 273 section 1.3 is slice 4A's
target and is not re-asserted as a hard line in this file.

The catalog material-name scan also covers ``device.py`` (when present)
and ``sandbox_sim.py``. Two quoted tokens in ``sandbox_sim.py`` collide
with catalog names without naming a material -- ``"fire"`` is a pass name
and ``"seed"`` is a JSON field key -- so those two are excluded there.

No browser or server runs here. The Node tests import the pure modules
directly with ``--experimental-default-type=module -e`` snippets, following
test_matter_3d_runtime.py, and skip only when node is absent.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks
from evolutionary_neural_networks.matter.chemistry import compile_catalog

REPO = Path(__file__).resolve().parents[2]
WEB = Path(evolutionary_neural_networks.__file__).parent / "web"
PACKAGE = Path(evolutionary_neural_networks.__file__).parent
NODE = shutil.which("node")

# Strict (< cap) line caps: existing frontend/sandbox caps plus the new
# brief 273 caps for matter_viewer.html, playbar.js, and sandbox_live.js.
LINE_CAPS = {
    "matter_viewer.html": 150,
    "matter/viewer.css": 360,
    "matter/sandbox.css": 200,
    "matter/decode.js": 400,
    "matter/canvas.js": 400,
    "matter/main.js": 400,
    "matter/geom3d.js": 400,
    "matter/view3d.js": 375,
    "matter/color3d.js": 100,
    "matter/markers3d.js": 100,
    "matter/math3d.js": 80,
    "matter/sandbox_edits.js": 100,
    "matter/sandbox_geom3d.js": 280,
    "matter/sandbox_input3d.js": 280,
    "matter/sandbox_ui.js": 380,
    "matter/sandbox_inspect.js": 250,
    "matter/playbar.js": 220,
    "matter/sandbox_live.js": 200,
}

# 120-column scope mirrors test_sandbox_web.py: the sandbox files and the
# touched HTML/CSS, plus the new modules. main.js/geom3d.js/view3d.js carry
# pre-existing over-long lines and stay out of this check, as there today.
COLUMN_FILES = [
    "matter_viewer.html",
    "matter/viewer.css",
    "matter/sandbox.css",
    "matter/sandbox_edits.js",
    "matter/sandbox_geom3d.js",
    "matter/sandbox_input3d.js",
    "matter/sandbox_ui.js",
    "matter/sandbox_inspect.js",
    "matter/color3d.js",
    "matter/markers3d.js",
    "matter/math3d.js",
    "matter/playbar.js",
    "matter/sandbox_live.js",
]

FORBIDDEN_TOKENS = ("innerHTML", "outerHTML", "eval(", "http://", "https://")
PLAYBAR_IDS = ("pause", "step", "reset", "speed", "spt", "seed", "perf-toggle")
# Quoted catalog names that legitimately appear in sandbox_sim.py as a
# pass name ("fire") and a field key ("seed"), not as material references.
SIM_NAME_COLLISIONS = {"fire", "seed"}


def _read(name: str) -> str:
    return (WEB / name).read_text()


def _css_rules(css: str) -> list[tuple[str, str]]:
    text = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    return [(m.group(1).strip(), m.group(2)) for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", text)]


def test_playbar_markup_and_bottom_position_in_panel3d() -> None:
    html = _read("matter_viewer.html")

    # The new playbar modules exist (fails first, before slices 4A/4B land).
    for name in ("matter/playbar.js", "matter/sandbox_live.js"):
        assert (WEB / name).is_file(), name

    # #playbar sits inside #panel3d, after #view3d, holding every control.
    panel_start = html.index('id="panel3d"')
    panel_end = html.index("</section>", panel_start)
    panel = html[panel_start:panel_end]
    playbar_at = panel.index('id="playbar"')
    assert playbar_at > panel.index('id="view3d"')
    assert re.search(r'<div id="playbar"[^>]*role="toolbar"', panel)
    playbar = panel[playbar_at:]
    for element_id in PLAYBAR_IDS:
        assert f'id="{element_id}"' in playbar, element_id
        assert html.count(f'id="{element_id}"') == 1, element_id
    assert "play-primary" in playbar

    # Compile banner and perf panel live in #panel3d alongside the playbar.
    assert '<div id="compile-banner"' in panel
    assert '<div id="perf-panel"' in panel

    # <header> keeps only title/status/message/theme: no playback controls.
    header = html[html.index("<header>") : html.index("</header>")]
    for element_id in ("pause", "step", "reset", "speed", "spt", "seed", "perf-toggle"):
        assert f'id="{element_id}"' not in header, element_id

    # Playbar hit targets are at least 40px tall (brief 273 section 1.3).
    playbar_rules = [body for selector, body in _css_rules(_read("matter/viewer.css")) if ".playbar" in selector]
    assert playbar_rules, "no .playbar rule in viewer.css"
    assert any(re.search(r"min-height:\s*40px", body) for body in playbar_rules), playbar_rules

    # Every web/matter file stays under its strict line cap.
    for name, cap in LINE_CAPS.items():
        path = WEB / name
        assert path.is_file(), name
        assert len(path.read_text().splitlines()) < cap, name

    # 120-column limit on the touched files (see COLUMN_FILES note above).
    for name in COLUMN_FILES:
        for lineno, line in enumerate(_read(name).splitlines(), start=1):
            assert len(line) <= 120, f"{name}:{lineno} exceeds 120 columns"

    # Safety tokens: zero in every matter JS module, as in the web tests.
    for path in sorted((WEB / "matter").glob("*.js")):
        text = path.read_text()
        for forbidden in FORBIDDEN_TOKENS:
            assert forbidden not in text, f"{path.name}: {forbidden}"
    assert "http://" not in html and "https://" not in html

    # CSS tokens only: no hex colors in viewer.css/sandbox.css (comments stripped).
    for name in ("matter/viewer.css", "matter/sandbox.css"):
        without_comments = re.sub(r"/\*.*?\*/", "", _read(name), flags=re.DOTALL)
        assert not re.search(r"#[0-9a-fA-F]{3,8}(?![0-9a-zA-Z])", without_comments), name

    # Zero hardcoded catalog material names, quoted, in the new modules
    # and in the viewer Python scope (see SIM_NAME_COLLISIONS above).
    chem = compile_catalog(PACKAGE / "matter" / "catalog")
    quoted_scopes = [(name, _read(name), set()) for name in ("matter/playbar.js", "matter/sandbox_live.js")]
    device = PACKAGE / "viewer" / "device.py"
    if device.is_file():
        quoted_scopes.append(("viewer/device.py", device.read_text(), set()))
    sim_text = (PACKAGE / "viewer" / "sandbox_sim.py").read_text()
    quoted_scopes.append(("viewer/sandbox_sim.py", sim_text, SIM_NAME_COLLISIONS))
    for scope_name, text, allowed in quoted_scopes:
        for material_name in chem.names:
            if material_name in allowed:
                continue
            for quote in ('"', "'", "`"):
                assert f"{quote}{material_name}{quote}" not in text, f"{scope_name}: {material_name}"


def run_node(source: str) -> None:
    result = subprocess.run(
        [NODE, "--experimental-default-type=module", "--input-type=module", "-e", source],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_playbar_optimistic_toggle_rollback_and_ordering_node() -> None:
    run_node(
        r"""
import assert from "node:assert/strict";
import { createControlState, createPerfMonitor, percentile }
  from "./src/evolutionary_neural_networks/web/matter/playbar.js";

// percentile: exact at the extremes, sane in the interior for any
// standard interpolation, and null on empty input.
assert.equal(percentile([], 50), null);
assert.equal(percentile([7], 95), 7);
const vals = Array.from({ length: 100 }, (_, i) => 100 - i);
assert.equal(percentile(vals, 0), 1);
assert.equal(percentile(vals, 100), 100);
assert.ok(percentile(vals, 50) >= 49.5 && percentile(vals, 50) <= 51, "p50");
assert.ok(percentile(vals, 95) >= 94.5 && percentile(vals, 95) <= 96, "p95");

// Perf monitor: frame stats come from intervals, draw stats from draw
// times, edit stats from edit->snap latencies, stepMs is the last step.
const perf = createPerfMonitor();
assert.equal(perf.summary().frameP50, null);
for (let i = 1; i <= 100; i++) {
  perf.recordFrame(i / 10, i);
  perf.recordEditMs(i);
}
perf.recordStepMs(42);
const summary = perf.summary();
assert.ok(summary.frameP50 >= 49.5 && summary.frameP50 <= 51, `frameP50 ${summary.frameP50}`);
assert.ok(summary.frameP95 >= 94.5 && summary.frameP95 <= 96, `frameP95 ${summary.frameP95}`);
assert.ok(summary.drawP95 >= 9.4 && summary.drawP95 <= 9.6, `drawP95 ${summary.drawP95}`);
assert.ok(summary.editP50 >= 49.5 && summary.editP50 <= 51, `editP50 ${summary.editP50}`);
assert.ok(summary.editP95 >= 94.5 && summary.editP95 <= 96, `editP95 ${summary.editP95}`);
assert.equal(summary.stepMs, 42);
assert.equal(summary.samples, 100);

// Optimistic toggle is synchronous: the next status is visible on the
// same tick, before any response could arrive.
const initial = { paused: false, status: "running", step: 5, tick: 9, max_tps: 10,
  steps_per_tick: 1, physics_ticks: 4, compiled: true, compile_state: "ready" };
const cs = createControlState(initial);
const first = cs.applyOptimistic({ action: "pause" });
assert.equal(typeof first.seq, "number");
assert.equal(first.prev.paused, false);
assert.equal(first.next.paused, true);
assert.equal(first.next.status, "paused");
assert.equal(cs.getStatus().paused, true);
assert.equal(cs.getStatus().status, "paused");

// Polls are ignored while a control request is in flight.
assert.equal(cs.adoptPoll({ ...initial, step: 6 }), false);
assert.equal(cs.getStatus().step, 5);

// Rollback of the latest seq restores the pre-click status.
const rolled = cs.rollback(first.seq);
assert.equal(rolled.paused, false);
assert.equal(cs.getStatus().paused, false);
assert.equal(cs.getStatus().status, "running");

// Out-of-order responses never revert a newer click: a stale rollback
// and a stale reconcile are both suppressed, the latest reconcile lands.
const cs2 = createControlState(initial);
const s1 = cs2.applyOptimistic({ action: "pause" });
const s2 = cs2.applyOptimistic({ action: "resume" });
assert.ok(s2.seq > s1.seq, "seq monotonic");
assert.equal(cs2.getStatus().paused, false);
assert.equal(cs2.getStatus().status, "running");
cs2.rollback(s1.seq);
assert.equal(cs2.getStatus().paused, false);
assert.equal(cs2.reconcile(s1.seq, { ...initial, paused: true, status: "paused", step: 99 }), false);
assert.equal(cs2.getStatus().step, 5);
assert.equal(cs2.reconcile(s2.seq, { ...initial, step: 6 }), true);
assert.equal(cs2.getStatus().step, 6);
// Once the latest control reconciles, polls apply again.
assert.equal(cs2.adoptPoll({ ...initial, step: 7 }), true);
assert.equal(cs2.getStatus().step, 7);

// Resume before the first compile reports "compiling", not "running".
const cs3 = createControlState({ ...initial, paused: true, status: "paused",
  compiled: false, compile_state: "warming" });
assert.equal(cs3.applyOptimistic({ action: "resume" }).next.status, "compiling");
assert.equal(cs3.getStatus().status, "compiling");

// Reset zeroes step/tick optimistically; set applies its fields at once.
const cs4 = createControlState(initial);
cs4.applyOptimistic({ action: "reset", seed: 3 });
assert.equal(cs4.getStatus().step, 0);
assert.equal(cs4.getStatus().tick, 0);
const cs5 = createControlState(initial);
cs5.applyOptimistic({ action: "set", max_tps: 20, steps_per_tick: 4, physics_ticks: 2 });
assert.equal(cs5.getStatus().max_tps, 20);
assert.equal(cs5.getStatus().steps_per_tick, 4);
assert.equal(cs5.getStatus().physics_ticks, 2);
"""
    )


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_pause_resume_do_not_await_edit_queue_and_reset_drops_pending_node() -> None:
    run_node(
        r"""
import assert from "node:assert/strict";
import { shouldFlushEdits, shouldDropQueuedEdits } from "./src/evolutionary_neural_networks/web/matter/playbar.js";
import { createEditQueue } from "./src/evolutionary_neural_networks/web/matter/sandbox_edits.js";

// Truth tables (brief 273 section 1.3): playback and settings never wait
// on the edit queue; world-state-dependent actions do; only reset drops.
for (const action of ["pause", "resume", "set", "edit", "reset"])
  assert.equal(shouldFlushEdits(action), false, action);
for (const action of ["undo", "redo", "snapshot", "restore", "preset", "step", "tick",
  "spawn_agent", "remove_agent", "clear_agents", "passes", "bogus"])
  assert.equal(shouldFlushEdits(action), true, action);
for (const action of ["pause", "resume", "set", "edit", "undo", "step", "tick"])
  assert.equal(shouldDropQueuedEdits(action), false, action);
assert.equal(shouldDropQueuedEdits("reset"), true);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
// The dispatch rule from brief 273 section 1.3, composed from the real
// queue and the real predicates: drop on reset, flush only when required.
function makePost(queue, dispatched) {
  return async (body) => {
    if (shouldDropQueuedEdits(body.action)) queue.dropPending();
    if (shouldFlushEdits(body.action)) await queue.flush();
    dispatched.push(body.action);
  };
}

// Stalled queue: one edit in flight behind a gate, one more pending.
let release;
const gate = new Promise((resolve) => { release = resolve; });
const sent = [];
let changes = 0;
const queue = createEditQueue(async (edit) => { sent.push(edit); await gate; },
  { delay: 1, onChange: () => { changes += 1; } });
const dispatched = [];
const post = makePost(queue, dispatched);
queue.push({ id: 1 });
await sleep(15);
assert.equal(sent.length, 1);
queue.push({ id: 2 });
assert.equal(queue.pendingCount, 1);
assert.deepEqual(queue.activeEdits().map((edit) => edit.id).sort(), [1, 2]);

// Pause and resume dispatch immediately despite the stalled edit.
const pPause = post({ action: "pause" });
await sleep(15);
assert.deepEqual(dispatched, ["pause"]);
const pResume = post({ action: "resume" });
await sleep(15);
assert.deepEqual(dispatched, ["pause", "resume"]);

// Undo does wait: it dispatches only after flush() drains the queue.
const pUndo = post({ action: "undo" });
await sleep(15);
assert.deepEqual(dispatched, ["pause", "resume"]);
release();
await Promise.all([pPause, pResume, pUndo]);
assert.deepEqual(dispatched, ["pause", "resume", "undo"]);
assert.ok(changes > 0, "onChange fired");

// Reset drops still-queued edits (coalesce timer pending) and dispatches
// at once; the dropped edits are never sent.
const sent2 = [];
let changes2 = 0;
const queue2 = createEditQueue(async (edit) => { sent2.push(edit); },
  { delay: 20, onChange: () => { changes2 += 1; } });
const dispatched2 = [];
const post2 = makePost(queue2, dispatched2);
queue2.push({ id: 9 });
queue2.push({ id: 10 });
assert.equal(queue2.pendingCount, 2);
assert.deepEqual(queue2.activeEdits().map((edit) => edit.id), [9, 10]);
const changesBefore = changes2;
const pReset = post2({ action: "reset" });
await sleep(5);
assert.deepEqual(dispatched2, ["reset"]);
assert.equal(queue2.pendingCount, 0);
assert.deepEqual(queue2.activeEdits(), []);
assert.ok(changes2 > changesBefore, "dropPending fired onChange");
await pReset;
await sleep(40);
assert.equal(sent2.length, 0);
"""
    )


NODE_CHECK_FILES = (
    "matter/playbar.js",
    "matter/sandbox_live.js",
    "matter/sandbox_edits.js",
    "matter/main.js",
    "matter/sandbox_ui.js",
    "matter/view3d.js",
)


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_sandbox_live_ghost_merge_and_32x16x32_frame_budget_node() -> None:
    for name in NODE_CHECK_FILES:
        path = WEB / name
        assert path.is_file(), name
        result = subprocess.run([NODE, "--check", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, f"{name}: {result.stdout}\n{result.stderr}"

    run_node(
        r"""
import assert from "node:assert/strict";
import { INSTANCE_STRIDE, cameraViewProj } from "./src/evolutionary_neural_networks/web/matter/geom3d.js";
import { expandEditCells, packPendingInstances, mergeGhostBuffers }
  from "./src/evolutionary_neural_networks/web/matter/sandbox_live.js";

const shape = [8, 8, 8];
const keyOf = (cells) => new Set(cells.map((c) => `${c[0]},${c[1]},${c[2]}`));
function inBounds(cells, world) {
  for (const [x, y, z] of cells)
    assert.ok(x >= 0 && y >= 0 && z >= 0 && x < world[0] && y < world[1] && z < world[2], `${x},${y},${z}`);
}
function cellsOf(edit, world, maxCells) {
  const cells = maxCells === undefined ? expandEditCells(edit, world) : expandEditCells(edit, world, maxCells);
  inBounds(cells, world);
  return cells;
}

// Single-cell ops at brush_size 0, including heat and charge brushes.
for (const edit of [
  { op: "paint", x: 3, y: 3, z: 3, material: 1 },
  { op: "erase", x: 3, y: 3, z: 3 },
  { op: "heat", x: 3, y: 3, z: 3, temp: 100 },
  { op: "charge", x: 3, y: 3, z: 3, charge: 5 },
]) {
  const editFull = { brush_size: 0, brush_shape: "cube", include_shell: false, ...edit };
  assert.deepEqual(cellsOf(editFull, shape), [[3, 3, 3]], edit.op);
}

// Cube brush radius 1 fills 27 cells; sphere radius 1 fills centre + faces.
const cube = cellsOf({ op: "paint", x: 3, y: 3, z: 3, material: 1, brush_size: 1,
  brush_shape: "cube", include_shell: false }, shape);
assert.equal(cube.length, 27);
assert.ok(keyOf(cube).has("2,2,2") && keyOf(cube).has("4,4,4"));
const sphere = cellsOf({ op: "paint", x: 3, y: 3, z: 3, material: 1, brush_size: 1,
  brush_shape: "sphere", include_shell: false }, shape);
assert.deepEqual(keyOf(sphere), new Set(["3,3,3", "2,3,3", "4,3,3", "3,2,3", "3,4,3", "3,3,2", "3,3,4"]));

// Box edits span both corners (order-free) and obey the shell guard.
const box = { op: "box", x0: 2, y0: 2, z0: 2, x1: 3, y1: 3, z1: 3, include_shell: true };
const boxCells = cellsOf(box, shape);
assert.equal(boxCells.length, 8);
assert.deepEqual(keyOf(cellsOf({ ...box, x0: 3, x1: 2, y0: 3, y1: 2, z0: 3, z1: 2 }, shape)), keyOf(boxCells));
const shellBox = { op: "box", x0: 0, y0: 0, z0: 0, x1: 1, y1: 1, z1: 1 };
assert.deepEqual(cellsOf({ ...shellBox, include_shell: false }, shape), [[1, 1, 1]]);
assert.equal(cellsOf({ ...shellBox, include_shell: true }, shape).length, 8);

// Brush shell guard and bounds clipping mirror the server brush rules.
assert.deepEqual(cellsOf({ op: "paint", x: 0, y: 3, z: 3, material: 1, brush_size: 0,
  brush_shape: "cube", include_shell: false }, shape), []);
assert.deepEqual(cellsOf({ op: "paint", x: 0, y: 3, z: 3, material: 1, brush_size: 0,
  brush_shape: "cube", include_shell: true }, shape), [[0, 3, 3]]);
assert.equal(cellsOf({ op: "paint", x: 7, y: 7, z: 7, material: 1, brush_size: 1,
  brush_shape: "cube", include_shell: true }, shape).length, 8);

// Batch edits concatenate their sub-edits.
const batch = cellsOf({ op: "batch", edits: [
  { op: "paint", x: 2, y: 2, z: 2, material: 1, brush_size: 0, brush_shape: "cube", include_shell: false },
  { op: "erase", x: 3, y: 3, z: 3, brush_size: 0, brush_shape: "cube", include_shell: false },
] }, shape);
assert.deepEqual(keyOf(batch), new Set(["2,2,2", "3,3,3"]));

// Cell caps: an explicit cap truncates, the default cap is 2048.
const capped = cellsOf({ op: "box", x0: 2, y0: 2, z0: 2, x1: 5, y1: 5, z1: 5, include_shell: true }, shape, 10);
assert.ok(capped.length <= 10 && capped.length > 0, `capped ${capped.length}`);
const bigShape = [32, 16, 32];
assert.equal(cellsOf({ op: "box", x0: 0, y0: 0, z0: 0, x1: 31, y1: 15, z1: 31,
  include_shell: true }, bigShape).length, 2048);
assert.equal(cellsOf({ op: "paint", x: 16, y: 8, z: 16, material: 1, brush_size: 2,
  brush_shape: "cube", include_shell: false }, bigShape).length, 125);

// Pending packing uses the shared 10-float stride, cell positions,
// 1.04 scale (as in packGhostInstances), and the painted material color.
const info = { palette: { colors: [[0, 0, 0], [200, 100, 50], [10, 20, 30]],
  states: ["gas", "solid", "liquid"], empty: [true, false, false] } };
const paintAt = (x, y, z, extra) => ({ op: "paint", x, y, z, material: 1, brush_size: 0,
  brush_shape: "cube", include_shell: false, ...extra });
const packed = packPendingInstances([paintAt(2, 3, 4)], info, shape);
assert.ok(packed instanceof Float32Array);
assert.equal(packed.length, INSTANCE_STRIDE);
assert.deepEqual([...packed.subarray(0, 3)], [2, 3, 4]);
for (const component of packed.subarray(3, 6)) assert.ok(Math.abs(component - 1.04) < 1e-6, `scale ${component}`);
const expectedRgb = [200 / 255, 100 / 255, 50 / 255];
for (let axis = 0; axis < 3; axis++)
  assert.ok(Math.abs(packed[6 + axis] - expectedRgb[axis]) < 1e-5, `rgb ${axis}`);
assert.ok(packed[9] > 0 && packed[9] <= 1, `alpha ${packed[9]}`);
assert.equal(packPendingInstances([], info, shape).length, 0);
assert.equal(packPendingInstances([paintAt(2, 3, 4),
  { op: "erase", x: 3, y: 3, z: 3, brush_size: 0, brush_shape: "cube", include_shell: false },
  { op: "heat", x: 4, y: 3, z: 3, temp: 1, brush_size: 0, brush_shape: "cube",
    include_shell: false }], info, shape).length, 30);
assert.equal(packPendingInstances([{ ...paintAt(3, 3, 3), brush_size: 1 }], info, shape).length, 270);

// Ghost merge concatenates hover and pending instances, empties included.
const hover = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
const pending = Float32Array.from(Array.from({ length: 20 }, (_, i) => i + 1));
const merged = mergeGhostBuffers(hover, pending);
assert.ok(merged instanceof Float32Array);
assert.equal(merged.length, 30);
assert.deepEqual(merged.subarray(0, 10), hover);
assert.deepEqual(merged.subarray(10, 30), pending);
assert.deepEqual(mergeGhostBuffers(new Float32Array(0), pending), pending);
assert.deepEqual(mergeGhostBuffers(hover, new Float32Array(0)), hover);

// Frame budget: 100 synthetic 32x16x32 orbit + paint-drag updates
// (expand + pack + merge + camera maths) stay under one 60fps frame.
const hoverOne = new Float32Array(INSTANCE_STRIDE);
function oneUpdate(i) {
  const cx = 8 + (i % 16), cz = 8 + (i % 16);
  const dragEdit = { op: "paint", x: cx, y: 8, z: cz, material: 1, brush_size: 2,
    brush_shape: "cube", include_shell: false };
  const cells = expandEditCells(dragEdit, bigShape);
  const packedDrag = packPendingInstances([dragEdit], info, bigShape);
  const mergedDrag = mergeGhostBuffers(hoverOne, packedDrag);
  const { vp } = cameraViewProj({ pitch: 0.5, yaw: i * 0.01, dist: 40, tx: 16, ty: 8, tz: 16 }, 1, false);
  return cells.length + mergedDrag.length + vp[0];
}
oneUpdate(0);
oneUpdate(1);
const times = [];
for (let i = 0; i < 100; i++) {
  const started = performance.now();
  oneUpdate(i);
  times.push(performance.now() - started);
}
times.sort((a, b) => a - b);
const p95 = times[Math.ceil(0.95 * times.length) - 1];
assert.ok(p95 < 16.7, `frame p95 ${p95} ms`);
"""
    )
