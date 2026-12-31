"""Run the sandbox edit queue, previews, picking, and pointer input in Node, and check what they send and draw."""

import pytest
from _node import needs_node, run_in_node

EDIT_QUEUE = """
import { createEditQueue } from "./sandbox/edits.js";
const sent = [], committed = [], errors = [];
let fail = false, release = null;
const send = async (edit) => {
  sent.push(edit);
  if (release) await new Promise((done) => { release = done; });
  if (fail) throw new Error("no");
};
const queue = createEditQueue(send, { delay: 1e6, maxBatch: 3, getEpoch: () => 7, onError: (e) => errors.push(e),
  onBatchCommitted: (_ms, edits) => committed.push(edits.length) });
for (const [x, stroke] of [[1, "a"], [2, "a"], [3, "b"], [4, "b"], [5, "b"], [6, "b"]]) queue.push({ x }, stroke);
await queue.flush();
// A batch holds one stroke and at most three edits. A batch of one edit is sent as that edit.
assert.deepEqual(sent, [{ op: "batch", epoch: 7, stroke: "a", edits: [{ x: 1 }, { x: 2 }] },
  { op: "batch", epoch: 7, stroke: "b", edits: [{ x: 3 }, { x: 4 }, { x: 5 }] }, { x: 6, epoch: 7, stroke: "b" }]);
assert.deepEqual(committed, [2, 3, 1]);

fail = true;
queue.push({ x: 7 });
await queue.flush();
assert.deepEqual([errors.length, committed.length, queue.activeEdits().length], [1, 3, 0]);

fail = false;
release = () => {};
queue.push({ x: 8 });
const sending = queue.flush();
await new Promise((done) => setTimeout(done));
queue.push({ x: 9 });
assert.equal(queue.flush(), sending); // One request at a time.
assert.deepEqual(queue.activeEdits(), [{ x: 8 }, { x: 9 }]);
queue.dropPending();
release();
await sending;
assert.equal(sent.at(-1).x, 8);
"""

PREVIEW = """
import { createSandboxLive } from "./sandbox/live.js";
import { expandEditCells, mergeGhostBuffers, packPendingInstances } from "./sandbox/live_preview.js";
const shape = [6, 6, 6];
const cells = (edit) => expandEditCells(edit, shape).map((cell) => cell.join("")).sort().join(" ");
assert.equal(cells({ op: "paint", x: 1, y: 2, z: 2, brush_size: 1, brush_shape: "sphere" }),
  "112 121 122 123 132 222"); // The outer shell cell 022 is skipped.
assert.equal(cells({ op: "erase", x: 0, y: 2, z: 2, include_shell: true }), "022");
assert.equal(cells({ op: "box", x0: 2, y0: 1, z0: 1, x1: 0, y1: 1, z1: 1 }), "111 211");
assert.equal(cells({ op: "box", x0: 0, y0: 1, z0: 1, x1: 1, y1: 1, z1: 1, include_shell: true }), "011 111");

const info = { shape, palette: { colors: [[0, 0, 0], [255, 0, 0]] } };
const color = (edit) => [...packPendingInstances([{ x: 2, y: 2, z: 2, ...edit }], info, shape)].slice(6, 9);
assert.deepEqual(color({ op: "paint", material: 1 }), [1, 0, 0]);
assert.ok(color({ op: "heat", delta_temp: -9 })[2] > color({ op: "heat", delta_temp: 9 })[2]); // Cooling is blue.
assert.deepEqual([...mergeGhostBuffers([1, 2], [3])], [1, 2, 3]);

// The ghost of a sent batch stays until the snapshot that shows its result.
let ghost = null;
const live = createSandboxLive({ info, view3d: { setGhost: (packed) => { ghost = packed.length; } } });
live.onBatchCommitted(0, [{ op: "paint", material: 1, x: 2, y: 2, z: 2 }]);
assert.equal(ghost, 10);
live.onSnapshot();
assert.equal(ghost, 0);
"""

GEOMETRY = """
import { brushOffsets, packGhostInstances, pickVoxelWithFace } from "./sandbox/geom3d.js";
import { cameraBasis, cameraRay, packInstances, pickVoxel } from "./view3d/geom.js";
import { agentPicker, packMarkers } from "./view3d/markers.js";
import { capsuleEntry, capsuleMesh } from "./view3d/capsule.js";
const shape = [6, 6, 6], at = (x, y, z) => (z * 6 + y) * 6 + x;
const material = new Uint8Array(216);
const snap = { shape, material, agents: [], overlays: {} };
const info = { palette: { empty: [true], states: [3, 0], colors: [[0, 0, 0], [100, 100, 100]] } };

// Rays of every direction from the middle of the world end at the cell that contains the point they aim at.
for (const target of [[1, 1, 1], [4, 1, 2], [1, 4, 3], [2, 1, 4], [4, 4, 4], [1, 2, 1], [3, 4, 1]]) {
  material.fill(0);
  material[at(...target)] = 1;
  const origin = [2.85, 2.2, 2.3], dir = target.map((v, i) => v + 0.5 - origin[i]);
  const hit = pickVoxel(origin, dir, snap, info, {});
  assert.deepEqual([hit.x, hit.y, hit.z], target);
  assert.equal(pickVoxel(origin, dir, snap, info, { cutX: target[0] - 1 }), null);
}

material.fill(0);
material[at(3, 2, 2)] = 1;
const pick = (opts, dx = -1, x = 9) => pickVoxelWithFace([x, 2.5, 2.5], [dx, 0, 0], snap, info, opts);
assert.deepEqual([pick({}).kind, pick({}).adjacent], ["voxel", [4, 2, 2]]);
assert.equal(pick({ hiddenMaterials: new Set([1]) }), null);
assert.deepEqual([pick({ plane: { axis: 0, index: 4 } }).kind, pick({ plane: { axis: 0, index: 4 } }).x], ["plane", 4]);
assert.equal(pick({ cutX: 3, plane: { axis: 0, index: 4 } }).kind, "voxel"); // The cut hides the plane.

assert.deepEqual([brushOffsets(1, "cube").length, brushOffsets(1, "sphere").length], [27, 7]);
const box = packGhostInstances({ box: { x0: 3, x1: 1, y0: 2, y1: 2, z0: 2, z1: 2 } }, info);
assert.deepEqual([...box.slice(0, 6)].map((v) => Number(v.toFixed(2))), [0.98, 1.98, 1.98, 3.04, 1.04, 1.04]);
const plane = packGhostInstances({ plane: { axis: 1, index: 3 }, size: shape }, info);
assert.deepEqual([...plane.slice(0, 6)].map((v) => Number(v.toFixed(2))), [0, 3.45, 0, 6, 0.1, 6]);

// A solid 3 by 3 by 3 block draws all cells but the middle one. A half-size layer tints pairs of cells alike.
material.fill(0);
for (let x = 1; x < 4; x++) for (let y = 1; y < 4; y++) for (let z = 1; z < 4; z++) material[at(x, y, z)] = 1;
assert.equal(packInstances(snap, info, {}, "none").opaqueCount, 26);
material.fill(0);
for (let x = 1; x < 5; x++) material[at(x, 2, 2)] = 1;
const data = new Uint8Array(27), layer = { shape: [3, 3, 3], worldShape: shape, lo: 0, hi: 1, data };
data[(1 * 3 + 1) * 3 + 1] = 255; // This covers the cells 2 and 3 on every axis.
const tinted = packInstances({ ...snap, overlays: { light: layer } }, info, {}, "light");
const reds = [0, 1, 2, 3].map((i) => tinted.opaque[i * 10 + 6]);
assert.ok(reds[1] > reds[0] && reds[1] === reds[2] && reds[0] === reds[3]);

const agent = { slot: 0, alive: true, x: 3, y: 2, z: 2, facing: 2 };
const markers = (agents, opts) => packMarkers({ ...snap, agents }, opts, null, []);
assert.equal(markers([agent, { ...agent, alive: false }], {}).opaqueCount, 3);
const nose = (facing) => [...markers([{ ...agent, facing }], {}).opaque.slice(20, 26)];
const reach = [0, 1, 2, 3].map((f) => [nose(f)[0] + nose(f)[3] / 2 - 3.5, nose(f)[2] + nose(f)[5] / 2 - 2.5]);
assert.deepEqual(reach.map((p) => p.map((v) => Math.sign(Math.round(v * 10)))), [[1, 0], [0, 1], [-1, 0], [0, -1]]);
const shifted = { ...agent, pose: [0.4, 0, 0, 0, 0, 0, -0.5, 0, 0] };
const packed = markers([shifted], {});
assert.deepEqual([packed.bodyCount, packed.opaqueCount], [1, 0]);
const [cx, cy, cz, dx, dy, dz] = packed.bodies;
assert.ok(Math.abs(cx - 3.9) < 1e-6 && Math.abs(cy - 2.45) < 1e-6 && cz === 2.5);
assert.ok(dx < -0.7 && dy === 0 && dz > 0.7);
const { positions, normals } = capsuleMesh();
assert.equal(positions.length, normals.length);
for (let i = 0; i < positions.length; i += 3) {
  const r = Math.hypot(positions[i], positions[i + 2]);
  const dy = Math.max(0, Math.abs(positions[i + 1]) - 0.1);
  assert.ok(Math.abs(Math.hypot(r, dy) - 0.35) < 1e-6);
  assert.ok(Math.abs(Math.hypot(normals[i], normals[i + 1], normals[i + 2]) - 1) < 1e-6);
}
assert.ok(Math.abs(capsuleEntry([3.9, 4, 2.5], [0, -1, 0], shifted) - 1.1) < 1e-6);
assert.equal(capsuleEntry([4.2, 4, 2.8], [0, -1, 0], shifted), null); // Outside the round cap.
assert.equal(capsuleEntry([3.9, 2.5, 2.5], [1, 0, 0], shifted), 0);
assert.equal(capsuleEntry([3.9, 2.91, 0], [0, 0, 1], shifted), null);
assert.ok(Math.abs(capsuleEntry([3.9, 2.5, 0], [0, 0, 1], shifted) - 2.15) < 1e-6);
for (const y of [2.05, 2.85]) {
  assert.equal(capsuleEntry([4.2, y, 0], [0, 0, 1], shifted), null); // The ray misses the rounded end.
  const entry = capsuleEntry([3.9, y, 0], [0, 0, 1], shifted);
  assert.ok(Math.abs(entry - (2.5 - Math.sqrt(0.35 ** 2 - 0.3 ** 2))) < 1e-6);
}
const pickShifted = agentPicker([4.1, 2.5, 0], [0, 0, 1], { ...snap, agents: [shifted] });
assert.equal(pickShifted([4, 2, 2]).slot, 0);
const agentHit = (y) => pickVoxelWithFace([9, y, 2.5], [-1, 0, 0], { ...snap, agents: [agent] }, info,
  { agents: true, hiddenMaterials: [1] });
assert.deepEqual([agentHit(2.5).kind, agentHit(2.99)], ["agent", null]); // The ray over the head misses.
const slanted = pickVoxelWithFace([3.05, 2.5, 1.9], [0.05, 0, 1], { ...snap, agents: [agent] }, info,
  { agents: true, hiddenMaterials: [1] });
assert.equal(slanted, null); // This ray enters the cell but passes beside the body.

// The ray through a corner of the screen leaves the camera at half the view angle on each axis.
const cam = { yaw: 0, pitch: 0, dist: 10, tx: 3, ty: 3, tz: 3 };
assert.deepEqual(cameraBasis(cam).eye, [3, 3, 13]);
const { dir } = cameraRay(cam, 2, 1, 1), tan = Math.tan(Math.PI / 8);
assert.ok(Math.abs(dir[0] / -dir[2] - 2 * tan) < 1e-9 && Math.abs(dir[1] / -dir[2] - tan) < 1e-9);
"""

INPUT = """
const on = {}, wire = { addEventListener: (name, run) => { on[name] = run; }, setPointerCapture() {} };
globalThis.document = { getElementById: () => wire };
globalThis.window = wire;
const { attachSandboxInput } = await import("./sandbox/input3d.js");
const shape = [8, 8, 8], material = new Uint8Array(512);
for (let x = 0; x < 8; x++) for (let z = 0; z < 8; z++) material[(z * 8 + 1) * 8 + x] = 1; // A floor at y = 1.
const snap = { shape, material, agents: [] };
const info = { palette: { empty: [true, false], colors: [[0, 0, 0], [9, 9, 9]] } };
const edits = [], commands = [], strokes = new Set();
let pauses = 0, picked = null;
const state = { tool: "attach", materialId: 1, brushRadius: 0, brushShape: "cube", tempValue: 40, chargeValue: 300,
  workPlaneOn: false, planeAxis: 1, planeIndex: 4, agentKind: "random", facing: 2 };
const visibility = { showShell: false, cutX: 7, cutY: 7, cutZ: 7 };
const view = { rayAt: (x, z) => ({ origin: [x / 10 + 0.5, 20, z / 10 + 0.5], dir: [0, -1, 0] }), // 10 pixels a cell.
  setGhost() {}, orbitBy() {}, panBy() {}, zoomBy() {} };
attachSandboxInput(view, { state, visibility, snap: () => snap, info: () => info, selected: () => null,
  postEdit: (edit, stroke) => { edits.push(edit); if (stroke) strokes.add(stroke); },
  postControl: (command) => commands.push(command), togglePause: () => { pauses += 1; },
  onPickMaterial: (id) => { picked = id; }, onToolChange() {}, onPlaneChange() {}, onSelect() {} });
const mouse = (name, x, z, extra) => on[name]({ pointerId: 1, button: 0, clientX: x * 10, clientY: z * 10, ...extra });
const click = (x, z, extra) => { mouse("pointerdown", x, z, extra); mouse("pointerup", x, z, extra); };
const key = (name, value, extra) => on[name]({ key: value, preventDefault() {}, ...extra });
const take = () => edits.splice(0).map(({ op, x, y, z, ...rest }) => [op, x, y, z, rest]);

// Attach paints on top of the floor, one edit for each new cell of the stroke.
mouse("pointerdown", 2, 3);
mouse("pointermove", 2, 3);
mouse("pointermove", 3, 3);
mouse("pointerup", 3, 3);
const brush = { brush_size: 0, brush_shape: "cube", include_shell: false };
const paint = { material: 1, ...brush };
assert.deepEqual(take(), [["paint", 2, 2, 3, paint], ["paint", 3, 2, 3, paint]]);
assert.equal(strokes.size, 1);

// Shift turns attach into erase, and heating into cooling.
key("keydown", "Shift", { shiftKey: true });
click(2, 3);
state.tool = "heat";
click(2, 3);
key("keyup", "Shift");
click(2, 3);
state.tool = "charge";
click(2, 3);
assert.deepEqual(take(), [["erase", 2, 1, 3, brush], ["heat", 2, 1, 3, { delta_temp: -40, ...brush }],
  ["heat", 2, 1, 3, { temp: 40, ...brush }], ["charge", 2, 1, 3, { charge: 127, ...brush }]]);

// A short right click erases and a short middle click picks the material. A camera drag does neither.
click(4, 4, { button: 2 });
click(4, 4, { button: 1 });
assert.deepEqual([take().length, picked], [1, 1]);
picked = null;
for (const button of [1, 2]) {
  mouse("pointerdown", 4, 4, { button });
  mouse("pointermove", 6, 4, { button });
  mouse("pointerup", 6, 4, { button });
}
assert.deepEqual([take().length, picked], [0, null]);

// Under a cut the ray ends in the cell above it. Attach paints there, but there is nothing to erase.
visibility.cutY = 0;
state.tool = "attach";
view.rayAt = (x, z) => ({ origin: [x / 10 + 0.5, -5, z / 10 + 0.5], dir: [0, 1, 0] });
click(2, 3);
state.tool = "erase";
click(2, 3);
assert.deepEqual(take().map((edit) => edit.slice(0, 4)), [["paint", 2, 1, 3]]);
visibility.cutY = 7;
view.rayAt = (x, z) => ({ origin: [x / 10 + 0.5, 20, z / 10 + 0.5], dir: [0, -1, 0] });

// A box takes a footprint drag, then a height of one cell for 10 pixels, then a click.
const box = (shiftKey) => {
  key(shiftKey ? "keydown" : "keyup", "Shift", { shiftKey });
  state.tool = "box";
  mouse("pointerdown", 2, 2);
  mouse("pointermove", 4, 3);
  mouse("pointerup", 4, 3);
  mouse("pointermove", 4, 1); // Two cells up from the start height of one.
  for (const [name, z] of [["pointerdown", 1], ["pointermove", 2], ["pointerup", 2]]) mouse(name, 4, z, { button: 2 });
  mouse("pointermove", 4, 2); // The camera drag moved the pointer, and the height stays.
  click(4, 2);
  key("keyup", "Shift");
  return edits.splice(0);
};
const range = { x0: 2, z0: 2, x1: 4, z1: 3 };
assert.deepEqual(box(false), [{ op: "box", include_shell: false, ...range, y0: 2, y1: 4, material: 1 }]);
assert.deepEqual(box(true), [{ op: "box", include_shell: false, ...range, y0: 1, y1: 3 }]); // No material: erase.
state.tool = "box";
click(2, 2);
click(5, 5, { button: 2 }); // An open box takes no erase.
key("keydown", "Escape");
assert.deepEqual(edits, []);

state.tool = "spawn";
click(5, 5);
key("keydown", "z", { ctrlKey: true });
key("keydown", "z", { ctrlKey: true, shiftKey: true });
key("keydown", ".");
key("keydown", ">", { shiftKey: true });
key("keydown", "ArrowRight", { shiftKey: true });
assert.deepEqual(commands, [{ action: "spawn_agent", x: 5, y: 2, z: 5, kind: "random", facing: 2 }, { action: "undo" },
  { action: "redo" }, { action: "tick", n: 1 }, { action: "tick", n: 4 }]);

// Space pauses, unless it was held to pan.
key("keydown", " ");
key("keyup", " ");
assert.equal(pauses, 1);
key("keydown", " ");
mouse("pointerdown", 1, 1);
mouse("pointermove", 3, 1);
mouse("pointerup", 3, 1);
key("keyup", " ");
assert.equal(pauses, 1);
"""

PRESETS = """
import { buildSimulationCard, syncPreset } from "./sandbox/cards.js";
const nodes = [], sent = [];
class Element {
  constructor() { this.children = []; nodes.push(this); }
  appendChild(child) { this.children.push(child); }
  setAttribute(key, value) { this[key] = value; }
  addEventListener(key, listener) { this[key] = listener; }
}
globalThis.document = { createElement: () => new Element() };
globalThis.Option = class { constructor(text, value) { this.value = value; } };
const status = { epoch: 0, preset: "groves" };
const info = { presets: ["empty", "groves", "valleys", "washes"] };
const ctx = { getStatus: () => status, post: (cmd) => sent.push(cmd) };
const ui = { root: new Element(), info, ctx };
buildSimulationCard(ui);
const select = nodes.find((el) => el["aria-label"] === "Preset");
assert.deepEqual(select.children.map((option) => option.value), info.presets);
assert.equal(select.value, "groves");
select.value = "valleys";
syncPreset(ui, status);
nodes.find((el) => el.textContent === "Load preset").click();
assert.deepEqual(sent, [{ action: "preset", name: "valleys" }]);
syncPreset(ui, { epoch: 1, preset: "valleys" });
select.value = "empty";
syncPreset(ui, { epoch: 2, preset: "valleys" });
assert.equal(select.value, "valleys");
syncPreset(ui, { epoch: 3, preset: "washes" });
assert.equal(select.value, "washes");
syncPreset(ui, { epoch: 4, preset: "stage3" });
assert.equal(select.value, "washes");
"""

SCRIPTS = {"edit queue": EDIT_QUEUE, "preview": PREVIEW, "geometry": GEOMETRY, "input": INPUT, "presets": PRESETS}


@needs_node
@pytest.mark.parametrize("name", SCRIPTS)
def test_sandbox_modules(tmp_path, name) -> None:
    run_in_node(tmp_path, SCRIPTS[name])
