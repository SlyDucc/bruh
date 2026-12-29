"""Run the training progress module in Node, with a stub page, and check the comparison of two runs."""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

MONITOR = Path(evolutionary_neural_networks.__file__).parent / "web/matter/monitor.js"

SCRIPT = """
import assert from "node:assert/strict";
let charts = [];
const page = { "monitor-summary": {}, "monitor-charts": { replaceChildren: (...c) => { charts = c; } } };
globalThis.document = { getElementById: (id) => page[id] };
const { createMonitor } = await import("./monitor.mjs");
const history = {
  a: [{ gen: 0, fitness_best: 1, food_best: 5 }, { gen: 1, fitness_best: 2, food_best: 6 }],
  b: [{ gen: 1, fitness_best: 7 }, { gen: 3, fitness_best: 8 }],
};
const offsets = [];
let rewritten = null, slow = null;
const update = createMonitor(async (action, { id, offset }) => {
  offsets.push(id + offset);
  if (id === slow) await new Promise((done) => setTimeout(done, 20));
  if (rewritten) return { rows: rewritten, start: 0, next: rewritten.length };
  return { rows: history[id].slice(offset), start: offset, next: history[id].length };
});
const run = { id: "a", state: "running", gens: 9 };
await update(run, "b");
const fitness = charts.find((c) => c.title === "Fitness");
assert.deepEqual(fitness.gens, [0, 1, 3]);
assert.deepEqual(fitness.series.map((s) => [s.name, s.values, s.slot, s.dashed]), [
  ["training best", [1, 2, null], undefined, undefined],
  ["training best (compared)", [null, 7, 8], 0, true]]);
assert.equal(charts.find((c) => c.title === "Food in training").series.length, 1);

history.a.push({ gen: 2, fitness_best: 3 }); // Only new rows arrive with the next poll.
await update(run, "b");
assert.deepEqual(offsets, ["a0", "b0", "a2", "b2"]);
assert.deepEqual(charts.find((c) => c.title === "Fitness").series[0].values, [1, 2, 3, null]);

const text = () => page["monitor-summary"].textContent;
history.c = [];
await update(run, "c");
assert.match(text(), /3 generations logged.*compared run has no logged generations/);
history.d = [{ gen: 0, fitness_best: 1 }, { gen: 0, fitness_best: 2 }];
await update(run, "d");
assert.match(text(), /started again/);

const before = charts; // Switch to another run and back. The answer of the other run comes last.
slow = "b";
const away = update({ id: "b", state: "running", gens: 9 }, "d");
assert.equal(charts.length, 0);
await Promise.all([away, update(run, "d")]);
assert.deepEqual(charts, before);
assert.match(text(), /3 generations logged/);

await update(run, null);
assert.deepEqual(charts.find((c) => c.title === "Fitness").series.map((s) => s.values), [[1, 2, 3]]);

history.e = [{ gen: 0, fitness_best: 1, eval_alive_frac: 0.5, val_goal_accuracy: 1, elapsed_s: 60 },
  { gen: 1, fitness_best: 2, eval_alive_frac: 0.5, val_goal_accuracy: 1, elapsed_s: 120 }];
const long = { id: "e", state: "running", gens: 5 };
await update(long, null);
assert.match(text(), /2 min elapsed.*about 3 min left/); // The generations 2, 3 and 4 are left, one minute each.
assert.deepEqual(charts.map((c) => c.title), ["Fitness", "Survival", "Task success held out"]);
assert.equal(charts.at(-1).series.length, 1); // The survival value is not shown a second time.

rewritten = [{ gen: 0, fitness_best: 9 }]; // The file is shorter than the offset, so the server starts again.
await update(long, null);
assert.deepEqual(charts[0].series[0].values, [9]);
rewritten = [{ gen: 0, post_energy_frac: 0.6, eval_post_energy_frac: 0.5, post_meals: 4,
  reached_change_frac: 0.8, eval_post_best_food_frac: 0.4 }];
await update({ ...long, id: "stage2" }, null);
assert.deepEqual(charts.map((c) => c.title), [
  "Energy reserve after the first change", "Share of meals with the highest food value",
  "Meals after the first change", "Survived to the first change"]);
assert.deepEqual(charts[0].series.map((s) => s.values), [[0.6], [0.5]]);
await update(undefined, null);
assert.equal(charts.length, 0);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js, which the CI runner has")
def test_compared_run_shares_the_axis_and_the_colors(tmp_path):
    (tmp_path / "monitor.mjs").write_text(MONITOR.read_text().replace("./line_chart.js", "./chart.mjs"))
    (tmp_path / "chart.mjs").write_text("export const lineChart = (title, gens, series) => ({ title, gens, series });")
    (tmp_path / "test.mjs").write_text(SCRIPT)
    result = subprocess.run(["node", "test.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
