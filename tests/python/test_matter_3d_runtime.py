"""Node runtime checks for the pure and WebGL-facing 3D building modules."""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not available")


def run_node(source: str) -> None:
    result = subprocess.run(
        [NODE, "--experimental-default-type=module", "--input-type=module", "-e", source],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


_VOXEL_PACKING_PREAMBLE_JS = r"""
import assert from "node:assert/strict";
import { overlayColor } from "./src/evolutionary_neural_networks/web/matter/color3d.js";
import { overlayColor as canvasOverlayColor } from "./src/evolutionary_neural_networks/web/matter/canvas.js";
import { makeScratch, packInstances } from "./src/evolutionary_neural_networks/web/matter/geom3d.js";
assert.equal(canvasOverlayColor, overlayColor);
import { packSandboxVoxels } from "./src/evolutionary_neural_networks/web/matter/sandbox_geom3d.js";
import { packMarkers } from "./src/evolutionary_neural_networks/web/matter/markers3d.js";

const info = { palette: {
  colors: [[0, 0, 0], [120, 130, 140], [180, 160, 110], [30, 90, 220], [230, 80, 20], [160, 160, 170]],
  states: ["gas", "solid", "powder", "liquid", "liquid", "gas"],
  empty: [true, false, false, false, false, false],
} };
const dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
function reference(snap, opts) {
  const [sx, sy, sz] = snap.shape, o = opts || {}, mat = snap.material;
  const at = (x, y, z) => x < 0 || y < 0 || z < 0 || x >= sx || y >= sy || z >= sz
    ? -1 : mat[(z * sy + y) * sx + x];
  const drawn = (x, y, z) => {
    if (x < 0 || y < 0 || z < 0 || x >= sx || y >= sy || z >= sz) return false;
    if (x > (o.cutX ?? sx - 1) || y > (o.cutY ?? sy - 1) || z > (o.cutZ ?? sz - 1)) return false;
    if (!o.showShell && (x === 0 || x === sx - 1 || y === 0 || y === sy - 1 || z === 0 || z === sz - 1)) {
      return false;
    }
    const id = at(x, y, z);
    return id >= 0 && !info.palette.empty[id] && !(o.hiddenMaterials || new Set()).has(id);
  };
  const drawnOpaque = (x, y, z) => {
    if (!drawn(x, y, z)) return false;
    const state = info.palette.states[at(x, y, z)];
    return state === "solid" || state === "powder";
  };
  const opaque = [], translucent = [];
  const put = (out, x, y, z, id, alpha) => {
    const c = info.palette.colors[id];
    out.push(x, y, z, 1, 1, 1, c[0] / 255, c[1] / 255, c[2] / 255, alpha);
  };
  for (let z = 0; z < sz; z++) for (let y = 0; y < sy; y++) for (let x = 0; x < sx; x++) {
    if (!drawn(x, y, z)) continue;
    const id = at(x, y, z), state = info.palette.states[id];
    const isOpaque = state === "solid" || state === "powder";
    let keep = false;
    for (const [dx, dy, dz] of dirs) {
      const nx = x + dx, ny = y + dy, nz = z + dz;
      if (isOpaque ? !drawnOpaque(nx, ny, nz) : at(nx, ny, nz) !== id && !drawnOpaque(nx, ny, nz)) {
        keep = true; break;
      }
    }
    if (keep) put(isOpaque ? opaque : translucent, x, y, z, id, isOpaque ? 1 : state === "liquid" ? 0.55 : 0.35);
  }
  return { opaque: Float32Array.from(opaque), translucent: Float32Array.from(translucent) };
}
let seed = 123456789;
const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
"""

_VOXEL_PACKING_LOOP_JS = r"""
for (const shape of [[8, 6, 10], [16, 8, 16]]) {
  for (let c = 0; c < 6; c++) {
    const [sx, sy, sz] = shape, material = new Uint8Array(sx * sy * sz);
    for (let i = 0; i < material.length; i++) material[i] = rand() < 0.35 ? 0 : 1 + Math.floor(rand() * 5);
    const opts = { showShell: c % 2 === 0, cutX: c % 3 === 0 ? sx - 3 : sx - 1,
      cutY: c % 2 ? sy - 2 : sy - 1, cutZ: sz - 1,
      hiddenMaterials: new Set(c % 3 === 1 ? [3] : c % 3 === 2 ? [1, 5] : []) };
    const snap = { shape, material, overlays: {}, agents: [] }, expected = reference(snap, opts);
    for (const packer of [packInstances, packSandboxVoxels]) {
      const actual = packer(snap, info, opts, "none", makeScratch());
      assert.deepEqual(actual.opaque.subarray(0, actual.opaqueCount * 10), expected.opaque);
      assert.deepEqual(actual.translucent.subarray(0, actual.translucentCount * 10), expected.translucent);
    }
  }
}
"""

_VOXEL_PACKING_OVERLAY_JS = r"""
const shape = [8, 8, 8], material = new Uint8Array(512);
material[(2 * 8 + 2) * 8 + 2] = 1;
const data = new Uint8Array(64).fill(51); // 20 C on the 0..100 payload scale
const layer = { lo: 0, hi: 100, range: { lo: 19.5, hi: 20.5 }, shape: [4, 4, 4], worldShape: shape, data };
const tinted = packInstances({ shape, material, overlays: { temp: layer } }, info, {}, "temp", makeScratch());
assert.equal(tinted.opaqueCount, 1);
const tint = overlayColor("temp", 0.5), base = info.palette.colors[1];
for (let axis = 0; axis < 3; axis++) {
  const expected = (base[axis] * (1 - tint[3]) + tint[axis] * tint[3]) / 255;
  assert.ok(Math.abs(tinted.opaque[6 + axis] - expected) < 1e-6);
}
const agents = [{ slot: 0, alive: true, x: 2, y: 2, z: 2, facing: 0 },
  { slot: 1, alive: true, x: 5, y: 2, z: 2, facing: 1 }];
const markers = packMarkers({ shape, agents }, { cutX: 3 }, null, [], makeScratch());
assert.equal(markers.opaqueCount, 2);
"""


def test_voxel_packing_matches_reference_and_uses_snapshot_overlay_range() -> None:
    run_node(_VOXEL_PACKING_PREAMBLE_JS + _VOXEL_PACKING_LOOP_JS)
    run_node(_VOXEL_PACKING_PREAMBLE_JS + _VOXEL_PACKING_OVERLAY_JS)


def test_camera_ray_avoids_inverse_and_matches_screen_ray() -> None:
    run_node(
        r"""
import assert from "node:assert/strict";
import { cameraRay, cameraViewProj, screenRay } from "./src/evolutionary_neural_networks/web/matter/geom3d.js";
for (const cam of [
  { pitch: 0.5, yaw: 0.7, dist: 20, tx: 4, ty: 3, tz: 5 },
  { pitch: -1.2, yaw: 2.4, dist: 8, tx: 0, ty: 2, tz: 3 },
]) {
  const { eye, invVp } = cameraViewProj(cam, 1.37);
  assert.equal(cameraViewProj(cam, 1.37, false).invVp, null);
  for (const [x, y] of [[0, 0], [-0.8, 0.4], [0.95, -0.7]]) {
    const expected = screenRay(x, y, invVp, eye), actual = cameraRay(cam, 1.37, x, y);
    assert.deepEqual(actual.origin, eye);
    for (let axis = 0; axis < 3; axis++) assert.ok(Math.abs(actual.dir[axis] - expected.dir[axis]) < 2e-6);
  }
}
"""
    )


def test_work_plane_is_one_instance_and_edit_queue_serializes_batches() -> None:
    run_node(
        r"""
import assert from "node:assert/strict";
import { INSTANCE_STRIDE } from "./src/evolutionary_neural_networks/web/matter/geom3d.js";
import { packGhostInstances } from "./src/evolutionary_neural_networks/web/matter/sandbox_geom3d.js";
import { createEditQueue } from "./src/evolutionary_neural_networks/web/matter/sandbox_edits.js";
const plane = packGhostInstances({ plane: { axis: 1, index: 2 }, size: [64, 32, 64] }, null);
assert.equal(plane.length, INSTANCE_STRIDE);
assert.deepEqual(plane.subarray(0, 6), Float32Array.from([0, 2.45, 0, 64, 0.1, 64]));

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let release, active = 0, maxActive = 0;
const gate = new Promise((resolve) => { release = resolve; }), sent = [];
const queue = createEditQueue(async (edit) => {
  active += 1; maxActive = Math.max(maxActive, active); sent.push(edit);
  if (sent.length === 1) await gate;
  active -= 1;
}, { delay: 5 });
queue.push({ id: 1 }); queue.push({ id: 2 }); queue.push({ id: 3 });
await sleep(20);
assert.equal(sent.length, 1);
assert.deepEqual(sent[0].edits.map((edit) => edit.id), [1, 2, 3]);
queue.push({ id: 4 }); queue.push({ id: 5 });
await sleep(10);
assert.equal(sent.length, 1);
release(); await queue.flush();
assert.deepEqual(sent[1].edits.map((edit) => edit.id), [4, 5]);
assert.equal(maxActive, 1);

const sizes = [], ids = [];
const large = createEditQueue(async (edit) => {
  const edits = edit.edits || [edit]; sizes.push(edits.length); ids.push(...edits.map((item) => item.id));
}, { delay: 1000 });
for (let id = 0; id < 520; id++) large.push({ id });
await large.flush();
assert.deepEqual(sizes, [512, 8]);
assert.deepEqual(ids, Array.from({ length: 520 }, (_, id) => id));
let errors = 0;
const recovered = [];
const resilient = createEditQueue(async (edit) => {
  if (edit.id === "bad") throw new Error("bad edit");
  recovered.push(edit.id);
}, { delay: 1000, onError: () => { errors += 1; } });
resilient.push({ id: "bad" }); await resilient.flush();
resilient.push({ id: "good" }); await resilient.flush();
assert.equal(errors, 1);
assert.deepEqual(recovered, ["good"]);
"""
    )


def test_box_drag_release_height_and_shift_erase() -> None:
    run_node(
        r"""
import assert from "node:assert/strict";
import { attachSandboxInput } from "./src/evolutionary_neural_networks/web/matter/sandbox_input3d.js";
class Events {
  constructor() { this.listeners = new Map(); }
  addEventListener(name, fn) {
    if (!this.listeners.has(name)) this.listeners.set(name, []);
    this.listeners.get(name).push(fn);
  }
  emit(name, event) { for (const fn of this.listeners.get(name) || []) fn(event); }
}
const canvas = new Events(), win = new Events();
canvas.setPointerCapture = () => {};
globalThis.window = win;
globalThis.document = { getElementById: (id) => id === "view3d" ? canvas : null };
const state = { tool: "box", materialId: 1, brushRadius: 0, brushShape: "cube", tempValue: 20, chargeValue: 0,
  showShell: false, cutX: 7, cutY: 7, cutZ: 7, hiddenMaterials: new Set(),
  workPlaneOn: false, planeAxis: 1, planeIndex: 2, visionCells: null, visionAim: null };
const snap = { shape: [8, 8, 8], material: new Uint8Array(512), overlays: {} };
for (const x of [2, 3, 4]) snap.material[(3 * 8 + 2) * 8 + x] = 1;
const info = { palette: { colors: [[0, 0, 0], [120, 130, 140]], empty: [true, false] } };
const ghosts = [], edits = [];
let rayCalls = 0;
const view = {
  rayAt(x) { rayCalls += 1; return { origin: [x + 0.5, 10, 3.5], dir: [0, -1, 0] }; },
  setGhost(packed) { ghosts.push(packed); },
};
const noop = () => {};
attachSandboxInput(view, { state, snap: () => snap, info: () => info, postEdit: (edit) => edits.push(edit),
  postControl: noop, onInspect: noop, onPickMaterial: noop, onSelect: noop, onToolChange: noop,
  onPlaneChange: noop, onBrushChange: noop, focusSearch: noop, togglePause: noop });
win.emit("keydown", { key: "Shift", shiftKey: true, target: { tagName: "CANVAS" } });
canvas.emit("pointerdown", { pointerId: 1, button: 0, clientX: 2, clientY: 100, shiftKey: true });
canvas.emit("pointermove", { pointerId: 1, clientX: 4, clientY: 105 });
canvas.emit("pointerup", { pointerId: 1, clientX: 4, clientY: 105 });
win.emit("keyup", { key: "Shift", shiftKey: false });
assert.equal(edits.length, 0); // footprint release enters height mode; it must not commit yet
const raysBeforeHeight = rayCalls;
canvas.emit("pointermove", { pointerId: 1, clientX: 4, clientY: 75 });
assert.equal(rayCalls, raysBeforeHeight); // sizing needs no voxel raycast
const ghost = ghosts.at(-1);
assert.equal(ghost.length, 10); // one box instance
assert.deepEqual([...ghost.subarray(0, 6)].map((v) => Math.round(v * 100) / 100),
  [1.98, 1.98, 2.98, 3.04, 4.04, 1.04]);
assert.ok(Math.abs(ghost[6] - 1) < 1e-6 && Math.abs(ghost[7] - 0.3) < 1e-6);
canvas.emit("pointerdown", { pointerId: 2, button: 0, clientX: 4, clientY: 75 });
canvas.emit("pointerup", { pointerId: 2, clientX: 4, clientY: 75 });
assert.deepEqual(edits, [{ op: "box", include_shell: false, x0: 2, y0: 2, z0: 3, x1: 4, y1: 5, z1: 3 }]);
"""
    )


def test_view3d_coalesces_frames_and_repacks_when_hidden_ids_change() -> None:
    run_node(
        r"""
import assert from "node:assert/strict";
import { createView3D } from "./src/evolutionary_neural_networks/web/matter/view3d.js";
let uploads = 0;
const draws = [];
const gl = {
  VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, COMPILE_STATUS: 3, LINK_STATUS: 4,
  ARRAY_BUFFER: 5, STATIC_DRAW: 6, DYNAMIC_DRAW: 7, FLOAT: 8, TRIANGLES: 9,
  COLOR_BUFFER_BIT: 1, DEPTH_BUFFER_BIT: 2, DEPTH_TEST: 10, CULL_FACE: 11, BACK: 12,
  BLEND: 13, SRC_ALPHA: 14, ONE_MINUS_SRC_ALPHA: 15,
  createShader: () => ({}), shaderSource() {}, compileShader() {}, getShaderParameter: () => true,
  deleteShader() {}, createProgram: () => ({}), attachShader() {}, linkProgram() {},
  getProgramParameter: () => true, deleteProgram() {}, getUniformLocation: () => ({}),
  createBuffer: () => ({}), bindBuffer() {}, bufferData() { uploads += 1; },
  createVertexArray: () => ({}), bindVertexArray() {}, enableVertexAttribArray() {},
  vertexAttribPointer() {}, vertexAttribDivisor() {}, viewport() {}, useProgram() {},
  uniformMatrix4fv() {}, clearColor() {}, clear() {}, enable() {}, disable() {}, cullFace() {},
  depthMask() {}, blendFunc() {}, drawArraysInstanced(_mode, _first, count) { draws.push(count); },
};
const canvas = new EventsTarget();
function EventsTarget() { this.listeners = new Map(); this.width = 0; this.height = 0; }
EventsTarget.prototype.addEventListener = function(name, fn) { this.listeners.set(name, fn); };
canvas.getContext = () => gl;
canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 640, height: 480 });
const frames = new Map();
let nextFrame = 1;
globalThis.window = { devicePixelRatio: 1, addEventListener() {},
  requestAnimationFrame(fn) { const id = nextFrame++; frames.set(id, fn); return id; },
  cancelAnimationFrame(id) { frames.delete(id); } };
globalThis.document = { documentElement: {} };
globalThis.getComputedStyle = () => ({ getPropertyValue: () => "#ffffff" });
const view = createView3D(canvas, {});
const shape = [8, 8, 8], material = new Uint8Array(512);
material[(2 * 8 + 2) * 8 + 2] = 1; material[(2 * 8 + 2) * 8 + 3] = 2;
const snap = { shape, material, overlays: {}, agents: [] };
const info = { shape, palette: { colors: [[0, 0, 0], [120, 130, 140], [20, 30, 40]],
  states: [3, 0, 0], empty: [true, false, false] } };
view.setInfo(info);
view.update(snap, { showShell: false, hiddenMaterials: new Set([1]) }, "none", null);
assert.equal(frames.size, 1);
for (const fn of [...frames.values()]) fn(0); frames.clear();
const before = uploads;
view.update(snap, { showShell: false, hiddenMaterials: new Set([2]) }, "none", null);
assert.equal(uploads, before + 1); // same hidden-set size, different contents: repack the one nonempty buffer
for (const fn of [...frames.values()]) fn(0); frames.clear();
const drawCount = draws.length;
view.orbitBy(2, 1); view.zoomBy(1.1); view.setGhost(new Float32Array(10));
assert.equal(frames.size, 1);
for (const fn of [...frames.values()]) fn(0); frames.clear();
assert.ok(draws.length > drawCount);
"""
    )
