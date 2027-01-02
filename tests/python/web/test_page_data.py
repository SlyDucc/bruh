"""Run the snapshot, playbar, chart, and slice modules in Node, and check the values that the page shows."""

import pytest
from _node import needs_node, run_in_node

DECODE = """
import { decodeSnapshot, materialAt, overlayAt, overlaySnapshotT, topAt } from "./decode.js";
const b64 = (values) => Buffer.from(values).toString("base64");
const count = (n) => Array.from({ length: n }, (_, i) => i);
const snap = decodeSnapshot({ step: 3, tick: 12, shape: [4, 6, 4], material: b64(count(96)),
  top_material: b64(count(16)), top_y: b64(count(16).map((i) => 10 + i)),
  overlays: { odor: { lo: 2, hi: 257, shape: [2, 3, 2], data: b64(count(12)) },
    temp: { lo: 0, hi: 1000, shape: [4, 6, 4], data: b64(Array(96).fill(51)) } },
  agents: { slot: [0, 1], x: [1, 2], inv_mat: [5, 6], inv_count: [1, 3], oxygen: [0.5, 0.25] } });

// Cells are stored with x fastest, then y, then z.
assert.equal(materialAt(snap, 3, 4, 1), (1 * 6 + 4) * 4 + 3);
assert.equal(materialAt(snap, 4, 0, 0), -1);
assert.deepEqual(topAt(snap, 1, 3), { material: 13, topY: 23 });

// One cell of a half-size layer covers two world cells on each axis.
assert.equal(overlayAt(snap.overlays.odor, 3, 4, 1).value, 2 + 5);
assert.equal(overlayAt(snap.overlays.odor, 1, 3, 2).value, 2 + (1 * 3 + 1) * 2);

// A uniform layer gets a range of one degree around its value, so it is drawn in the middle of the ramp.
const { lo, hi } = snap.overlays.temp.range;
assert.ok(Math.abs(lo - 199.5) < 1e-9 && Math.abs(hi - 200.5) < 1e-9);
assert.ok(Math.abs(overlaySnapshotT(snap.overlays.temp, 0, 0, 0) - 0.5) < 1e-9);

const { x, inv_mat, inv_count, oxygen } = snap.agents[1];
assert.deepEqual([x, inv_mat, inv_count, oxygen], [2, 6, 3, 0.25]);
"""

SEASON = """
import { seasonView } from "./season.js";
const light = { lo: 0, hi: 1, shape: [4, 2, 1], data: [0, 0, 0, 0, 64, 110, 255, 110] };
const snap = { shape: light.shape, step: 960, overlays: { light },
  agents: [{ slot: 0, x: 2, alive: true }, { slot: 1, x: 3, alive: false }] };
assert.equal(seasonView(snap, 0), null);
const first = seasonView(snap, 960);
assert.deepEqual([first.year, first.day], [1, 960]);
assert.deepEqual(first.bodies, [{ slot: 0, x: 2, light: 1 }]);
assert.deepEqual(first.sky, [64/255, 110/255, 1, 110/255]);
const next = seasonView({ ...snap, step: 961 }, 960);
assert.deepEqual([next.year, next.day], [2, 1]);
"""

CONTROL_STATE = """
import { createControlState, isStalePoll, percentile } from "./playbar.js";
const control = createControlState({ paused: false, status: "running", step: 9, tick: 36 });
const pause = control.applyOptimistic({ action: "pause" });
assert.equal(control.getStatus().paused, true);
assert.equal(control.adoptPoll({ paused: false }), false); // The server has not answered the command yet.
assert.equal(control.rollback(pause.seq).paused, false);
assert.equal(control.adoptPoll({ step: 10 }), true);

const first = control.applyOptimistic({ action: "pause" }), second = control.applyOptimistic({ action: "reset" });
assert.deepEqual([control.getStatus().step, control.getStatus().tick], [0, 0]);
assert.equal(control.reconcile(first.seq, { paused: false }), false); // An answer to an older command.
assert.equal(control.reconcile(second.seq, { step: 0, paused: true }), true);

assert.ok(isStalePoll(1, 2) && !isStalePoll(2, 2));
assert.equal(percentile([30, 10, 20, 40], 50), 25);
assert.equal(percentile([], 50), null);
"""

PLAYBAR = """
class Node {
  constructor() { this.listeners = {}; this.classList = { toggle() {} }; this.value = ""; }
  addEventListener(name, run) { this.listeners[name] = run; }
  replaceChildren() {}
  appendChild() {}
  setAttribute() {}
}
globalThis.document = { createElement: () => new Node() };
let answer = { ok: true, body: { status: "paused", paused: true, step: 1 } };
const sent = [], calls = [];
globalThis.fetch = async (url, options) => {
  sent.push(JSON.parse(options.body));
  if (!answer) throw new Error("offline");
  return { ok: answer.ok, json: async () => answer.body };
};
const { createPlaybarController } = await import("./playbar_controller.js");
const els = Object.fromEntries(["message", "pause", "reset", "seed", "status"].map((name) => [name, new Node()]));
const playbar = createPlaybarController(els, { autoPoll: false, flushEdits: async () => calls.push("flush"),
  dropPendingEdits: () => calls.push("drop"), refreshStateNow: () => calls.push("refresh") });
const post = async (action) => { calls.length = 0; await playbar.post({ action }); return calls.join(" "); };

await playbar.togglePause(); // The page starts with no status, which counts as running.
await playbar.togglePause();
assert.deepEqual(sent.map((body) => body.action), ["pause", "resume"]);

// Queued edits go first, except when the command drops them or does not depend on them.
assert.equal(await post("undo"), "flush refresh");
assert.equal(await post("remove_agent"), "flush refresh");
assert.equal(await post("step"), "flush");
assert.equal(await post("reset"), "drop refresh");
assert.equal(await post("pause"), "");

answer = { ok: false, body: { error: "no" } };
await playbar.post({ action: "resume" });
assert.equal(playbar.getStatus().paused, true); // The refused command left no trace.
assert.equal(els.message.textContent, "no");
answer = null;
await playbar.post({ action: "resume" });
assert.equal(playbar.getStatus().paused, true); // The same without a connection.
answer = { ok: true, body: {} };

const count = sent.length;
for (const seed of ["4294967296", "-1", "1.5", ""]) { els.seed.value = seed; els.reset.listeners.click(); }
assert.equal(sent.length, count);
els.seed.value = "4294967295";
els.reset.listeners.click();
await new Promise((done) => setTimeout(done));
assert.deepEqual(sent.at(-1), { action: "reset", seed: 4294967295 });
"""

LINE_CHART = """
class Node {
  constructor() { this.children = []; this.attributes = {}; this.style = {}; }
  setAttribute(name, value) { this.attributes[name] = value; }
  append(...nodes) { this.children.push(...nodes); }
}
const made = [];
const create = (tag) => { const node = new Node(); node.tag = tag; made.push(node); return node; };
globalThis.document = { querySelector: () => ({ namespaceURI: "svg" }), createElement: create,
  createElementNS: (_ns, tag) => create(tag) };
const { lineChart } = await import("./line_chart.js");
const draw = (values) => {
  made.length = 0;
  lineChart("Energy", values.map((_, i) => i), [{ name: "mean", values }]);
  const points = made.find((node) => node.tag === "polyline").attributes.points;
  return { heights: points.split(" ").map((point) => Number(point.split(",")[1])),
    latest: made.find((node) => node.tag === "b").textContent };
};
const rising = draw([10, 20, null]);
assert.ok(rising.heights[0] > rising.heights[1]); // A larger value is higher, which is a smaller y.
assert.equal(rising.latest, "20 (gen 1)"); // The last row has no value.
assert.ok(draw([5, 5]).heights.every(Number.isFinite));
"""

METRICS_CHART = """
import { writeFileSync } from "node:fs";
writeFileSync("line_chart.js", "export const lineChart = (title, steps) => steps;"); // This is a copy of the folder.
const { createEnergyChart } = await import("./metrics_chart.js");
let shown = null, now = 0, timers = [], rows = [];
const asked = [];
Date.now = () => now;
globalThis.setTimeout = (run, delay) => { timers.push([run, delay]); return timers.length; };
globalThis.clearTimeout = () => {};
globalThis.fetch = async (url) => {
  const since = Number(url.split("=")[1]);
  asked.push(since);
  return { ok: true, json: async () => rows.filter((row) => row.step > since) };
};
const events = {};
const chart = createEnergyChart({ replaceChildren: (steps) => { shown = steps; },
  addEventListener: (name, fn) => { events[name] = fn; } });
const world = (...steps) => { rows = steps.map((step) => ({ step, energy_mean: 1, alive_count: 1 })); };
const update = (step) => { now += 1000; return chart.update(step); };

world(1, 2);
await update(2);
world(1, 2, 3);
await update(3);
assert.deepEqual([shown, asked], [[1, 2, 3], [-1, 2]]); // The second poll asks only for the new rows.

world(1, 2); // A restored snapshot goes back, so the later rows are gone.
await update(2);
assert.deepEqual([shown, asked.at(-1)], [[1, 2], -1]);

world(1, 2, 3, 4);
now += 1000;
const polls = [chart.update(3), chart.update(4)]; // The second one waits for the first and then polls again.
await Promise.all(polls);
assert.equal(timers.length, 1);

world(...Array.from({ length: 2005 }, (_, i) => i + 1));
await update(2005);
assert.deepEqual([shown.length, shown.at(-1)], [2000, 2005]); // The oldest rows go first.

// The simulator took more steps between producing a snapshot and answering the history request.
world(2006, 2007, 2008, 2009);
await update(2006);
await update(2007);
assert.deepEqual(asked.slice(-2), [2005, 2009]);
assert.equal(shown.length, 2000);
assert.equal(shown.at(-1), 2009);
events.pointermove({target: {closest: () => true}});
world(2010, 2011);
await update(2011);
assert.equal(shown.at(-1), 2009);
events.pointerleave();
assert.equal(shown.at(-1), 2011);
"""

SLICES = """
import { decodeSnapshot } from "./decode.js";
import { packInstances } from "./view3d/geom.js";
import { overlayColor } from "./view3d/color.js";
const drawn = [];
const context = () => ({ setTransform() {}, drawImage() {}, strokeRect() {}, fillRect() {}, beginPath() {}, fill() {},
  arc: (x, y, r) => drawn.push(["circle", [x, y, r]]),
  stroke() {}, setLineDash() {}, createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
  putImageData: (img) => drawn.push(["image", img.data]), moveTo: (...p) => drawn.push(["from", p]),
  lineTo: (...p) => drawn.push(["to", p]) });
globalThis.document = { createElement: () => ({ getContext: context }) };
const { drawSideView, drawTopView } = await import("./canvas.js");
const snap = { shape: [2, 3, 1], material: [1, 0, 0, 0, 0, 0], topMaterial: [0, 0], topY: [0, 0], overlays: {} };
const info = { palette: { colors: [[0, 0, 0], [200, 0, 0]] } }, opts = { z: 0, cssVar: () => "red" };
drawSideView({ getContext: context }, { ...snap, agents: [] }, info, opts);
assert.equal(drawn.at(-1)[1][2 * 2 * 4], 200); // The cell at y = 0 is in the bottom row.

// Two identical blocks at the surface. Only the second one is on fire.
const b64 = (values) => Buffer.from(values).toString("base64");
const lit = decodeSnapshot({ shape: [2, 3, 1], material: b64([0, 0, 1, 1, 0, 0]), burning: b64([8]),
  top_material: b64([1, 1]), top_y: b64([1, 1]) });
drawSideView({ getContext: context }, lit, info, opts);
assert.deepEqual([...drawn.at(-1)[1].slice(8, 16)], [200, 0, 0, 255, 241, 90, 0, 255]);
drawTopView({ getContext: context }, lit, info, opts);
assert.deepEqual([...drawn.at(-1)[1]], [200, 0, 0, 255, 241, 90, 0, 255]);
const blocks = packInstances(lit, { palette: { ...info.palette, empty: [true, false] } }, { showShell: true });
assert.equal(blocks.opaqueCount, 2);
assert.deepEqual([...blocks.opaque.slice(16, 19)].map(c => Math.round(c * 255)), [241, 90, 0]);
assert.equal(blocks.opaque[3], blocks.opaque[13]);
assert.deepEqual(info.palette.colors[1], [200, 0, 0]);

const at = { alive: true, slot: 0, x: 0, y: 0, z: 0 };
for (const [facing, dx, dz] of [[0, 0.4, 0], [1, 0, 0.4], [2, -0.4, 0], [3, 0, -0.4]]) {
  drawTopView({ getContext: context }, { ...snap, agents: [{ ...at, facing }] }, info, opts);
  assert.deepEqual(drawn.slice(-2), [["from", [0.5, 0.5]], ["to", [0.5 + dx, 0.5 + dz]]]);
}
// Head yaw turns the gaze away from the body. A vertical gaze projects to the center of the map marker.
for (const [pitch, expectedZ] of [[0, 0.745], [1, 0.5], [-1, 0.5]]) {
  const pose = [0.25, 0, 0, 0, 0, 0, 0.25, pitch, 0.75];
  drawn.length = 0;
  drawTopView({ getContext: context }, { ...snap, agents: [{ ...at, facing: 0, pose }] }, info, opts);
  assert.deepEqual(drawn.map(([op]) => op), ["image", "circle", "circle"]);
  assert.deepEqual(drawn[1][1], [0.75, 0.5, 0.35]);
  const [x, z, radius] = drawn[2][1];
  assert.ok(Math.abs(x - 0.75) < 1e-6 && Math.abs(z - expectedZ) < 1e-6 && radius < 0.35);
}
assert.deepEqual(overlayColor("light", 0), [10, 10, 30, 0]);
assert.deepEqual(overlayColor("light", 0.5), [130, 113, 60, 0.275]);
assert.deepEqual(overlayColor("temp", 1), [200, 40, 30, 0.55]);
"""

SCRIPTS = {
    "decode": DECODE,
    "season": SEASON,
    "control state": CONTROL_STATE,
    "playbar": PLAYBAR,
    "line chart": LINE_CHART,
    "metrics chart": METRICS_CHART,
    "slices": SLICES,
}


@needs_node
@pytest.mark.parametrize("name", SCRIPTS)
def test_page_data(tmp_path, name) -> None:
    run_in_node(tmp_path, SCRIPTS[name])
