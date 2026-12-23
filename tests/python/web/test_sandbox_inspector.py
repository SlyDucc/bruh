"""Run the sandbox inspector module in Node, with a stub page and server, and check that it follows an agent."""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

INSPECT = Path(evolutionary_neural_networks.__file__).parent / "web/matter/sandbox/inspect.js"

SCRIPT = """
import assert from "node:assert/strict";
class Node {
  constructor() { this.children = []; this.listeners = {}; }
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren(...children) { this.children = children; }
  addEventListener(name, run) { this.listeners[name] = run; }
}
globalThis.document = { createElement: () => new Node() };
const agent = { alive: true, x: 4 };
let open = 0, most = 0, requests = 0;
globalThis.fetch = async (url) => {
  const cell = /x=(\\d)/.exec(url);
  if (cell) { // The answer for cell 1 takes longer than the answer for cell 2.
    await wait(cell[1] === "1" ? 30 : 0);
    return { ok: true, json: async () => ({ x: Number(cell[1]), y: 0, z: 0, material_name: "sand" }) };
  }
  requests += 1;
  if (!/slot=2$/.test(url)) return { ok: false, json: async () => ({ error: "no such slot" }) };
  open += 1; most = Math.max(most, open);
  const data = { slot: 2, alive: agent.alive, pos: [agent.x, 1, 1], aim_pos: [agent.x + 1, 1, 1],
    visible_cells: [[agent.x + 1, 1, 1]] };
  await new Promise((done) => setTimeout(done, 20));
  open -= 1;
  return { ok: true, json: async () => data };
};
const { createInspector } = await import("./inspect.mjs");
let seen = null;
const root = new Node();
const inspector = createInspector(root, {
  stateNames: [], isOpen: () => true, onVision: (cells, aim) => { seen = { cells, aim }; } });
const wait = (ms) => new Promise((done) => setTimeout(done, ms));

await Promise.all([inspector.inspectCell(1, 0, 0), inspector.inspectCell(2, 0, 0)]);
assert.equal(root.children[1].children[1].textContent, "(2, 0, 0)");

await inspector.inspectAgent(2);
assert.deepEqual(seen, { cells: [[5, 1, 1]], aim: [5, 1, 1] });

agent.x = 5; // The agent moves one cell, and many snapshots arrive at once.
for (let i = 0; i < 20; i++) inspector.refresh();
await wait(600);
assert.deepEqual(seen, { cells: [[6, 1, 1]], aim: [6, 1, 1] });
assert.equal(most, 1);
assert.ok(requests <= 3, `${requests} requests for one move`);

const agentBox = root.children.at(-1);
const rows = agentBox.children.length;
await Promise.all([inspector.inspectAgent(2), inspector.inspectAgent(2)]);
assert.equal(agentBox.children.length, rows, "two answers must not add their rows twice");

const late = inspector.inspectAgent(2);
inspector.clearAgent();
await late;
assert.deepEqual(seen, { cells: null, aim: null });
assert.equal(agentBox.children.length, 0, "an answer that comes late must not come back");

await inspector.inspectAgent(99); // The person can type a slot that does not exist.
const asked = requests;
inspector.refresh();
await wait(300);
assert.equal(requests, asked);

await inspector.inspectAgent(2);
inspector.clearAgent(); // The page does this when a new world starts.
assert.deepEqual(seen, { cells: null, aim: null });
const before = requests;
inspector.refresh();
await wait(300);
assert.equal(requests, before);

await inspector.inspectAgent(2);
agent.alive = false;
inspector.refresh();
await wait(300);
assert.deepEqual(seen, { cells: null, aim: null });
agent.alive = true; // A new agent in the slot is not the agent that the person chose.
inspector.refresh();
await wait(300);
assert.deepEqual(seen, { cells: null, aim: null });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js, which the CI runner has")
def test_senses_follow_the_agent_and_stop_with_it(tmp_path):
    (tmp_path / "inspect.mjs").write_text(INSPECT.read_text())
    (tmp_path / "test.mjs").write_text(SCRIPT)
    result = subprocess.run(["node", "test.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
