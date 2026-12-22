"""Run the visibility, camera, dock, and agents table modules in Node, with a stub page."""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

WEB = Path(evolutionary_neural_networks.__file__).parent / "web/matter"

PAGE = """
import assert from "node:assert/strict";
class Node {
  constructor() { this.style = { setProperty: (name, value) => { this.style[name] = value; } }; this.listeners = {}; }
  addEventListener(name, run) { this.listeners[name] = run; }
  setAttribute() {}
  querySelector() { return new Node(); }
  append() {}
}
const nodes = {};
globalThis.document = { getElementById: (id) => (nodes[id] ??= new Node()), createElement: () => new Node() };
"""

CAMERA = """
import assert from "node:assert/strict";
import { cameraViewProj, defaultCamera, refitCamera } from "./view3d/geom.js";
for (const shape of [[32, 16, 32], [16, 16, 16], [64, 8, 12], [8, 40, 8]]) {
  for (const aspect of [0.4, 1, 1.6, 3]) {
    const { vp } = cameraViewProj(defaultCamera(shape, aspect), aspect, false);
    let reach = 0;
    for (let corner = 0; corner < 8; corner++) {
      const p = shape.map((size, i) => ((corner >> i) & 1 ? size : 0));
      const at = (row) => vp[row] * p[0] + vp[4 + row] * p[1] + vp[8 + row] * p[2] + vp[12 + row];
      assert.ok(at(3) > 0);
      reach = Math.max(reach, Math.abs(at(0) / at(3)), Math.abs(at(1) / at(3)));
    }
    assert.ok(reach <= 1 && reach > 0.85, `${shape} at aspect ${aspect} reaches ${reach}`);
  }
}
const cam = { ...defaultCamera([32, 16, 32], 1.6), shapeKey: "32,16,32" };
assert.equal(refitCamera(cam, [32, 16, 32], 1.6), cam);
const narrow = refitCamera(cam, [32, 16, 32], 0.6);
assert.equal(narrow.dist, defaultCamera([32, 16, 32], 0.6).dist);
assert.equal(narrow.shapeKey, cam.shapeKey);
narrow.yaw += 0.1; // A person moved the camera.
assert.equal(refitCamera(narrow, [32, 16, 32], 2), narrow);
"""

VISIBILITY = (
    PAGE
    + """
const { createVisibility } = await import("./visibility.js");
let changes = 0;
const view = createVisibility(() => { changes += 1; });
view.fit([8, 6, 4]);
assert.deepEqual(view.state, { cutX: 7, cutY: 5, cutZ: 3, showShell: false });

nodes["cut-x"].value = "2";
nodes["cut-x"].listeners.input();
nodes["show-shell"].checked = true;
nodes["show-shell"].listeners.change();
assert.equal(nodes["cut-x-readout"].textContent, "x = 2 / 7");
assert.equal(changes, 2);

view.fit([8, 6, 4]); // A new world of the same size.
assert.deepEqual(view.state, { cutX: 2, cutY: 5, cutZ: 3, showShell: true });
view.fit([4, 4, 9]);
assert.deepEqual(view.state, { cutX: 3, cutY: 3, cutZ: 8, showShell: false });

nodes["cut-z"].value = "1";
nodes["cut-z"].listeners.input();
nodes["reset-cuts"].listeners.click();
assert.equal(view.state.cutZ, 8);

view.showScale("temp", "0", "20");
assert.equal(nodes["overlay-scale"].hidden, false);
assert.match(nodes["overlay-ramp"].style.background, /^linear-gradient\\(to right, rgba\\(41, 76, 200, 0\\)/);
view.showScale(null);
assert.equal(nodes["overlay-scale"].hidden, true);
"""
)

DOCK = (
    PAGE
    + """
let total = 1400, resize = null;
globalThis.window = { addEventListener: (name, run) => { resize = run; } };
globalThis.location = { hash: "" };
globalThis.history = { replaceState() {} };
globalThis.localStorage = { getItem: () => "500", setItem() {} };
const { createDock } = await import("./dock.js");
const dock = document.getElementById("dock");
dock.parentElement = { getBoundingClientRect: () => ({ width: total }) };
createDock(["View"], () => {});
assert.equal(dock.style["--dock-width"], "500px");
total = 400; resize();
assert.equal(dock.style["--dock-width"], "240px");
total = 1400; resize();
assert.equal(dock.style["--dock-width"], "500px");
"""
)

AGENTS = """
import assert from "node:assert/strict";
class Node {
  constructor() { this.children = []; this.listeners = {}; this.textContent = ""; }
  addEventListener(name, run) { this.listeners[name] = run; }
  appendChild(child) { child.parent = this; this.children.push(child); }
  remove() { this.parent.children.splice(this.parent.children.indexOf(this), 1); }
}
globalThis.document = { createElement: () => new Node() };
const { createAgentsTable } = await import("./agents_table.js");
const body = new Node(), picked = [];
const table = createAgentsTable(body, (agent) => picked.push(agent));
const texts = (agent) => [String(agent.slot), String(agent.x)];
const before = [{ slot: 0, x: 1 }, { slot: 1, x: 5 }], after = [{ slot: 0, x: 2 }, { slot: 1, x: 6 }];
table.update(before, before[0], texts);
const [first, second] = body.children, cell = second.children[1];
table.update(after, after[1], texts);
assert.ok(body.children[0] === first && body.children[1] === second && second.children[1] === cell);
assert.equal(second.children.length, 2);
assert.equal(cell.textContent, "6");
assert.deepEqual([first.className, second.className], ["", "selected"]);
second.listeners.click();
assert.equal(picked[0], after[1]);
table.update([], null, texts);
assert.equal(body.children.length, 0);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed.")
@pytest.mark.parametrize("script", [CAMERA, VISIBILITY, DOCK, AGENTS], ids=["camera", "visibility", "dock", "agents"])
def test_view_controls(tmp_path: Path, script: str) -> None:
    """The camera frames the world, cuts and dock width stay set, and the agents table keeps its rows."""
    shutil.copytree(WEB, tmp_path / "web")
    (tmp_path / "web/package.json").write_text('{"type": "module"}', encoding="utf-8")
    (tmp_path / "web/check.js").write_text(script, encoding="utf-8")
    subprocess.run(["node", "check.js"], cwd=tmp_path / "web", check=True, timeout=30)
