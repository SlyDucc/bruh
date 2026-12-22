"""Run the agent charts of the Metrics page in Node, with a stub page, and check which charts it draws."""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

METRICS = Path(evolutionary_neural_networks.__file__).parent / "web/matter/metrics_chart.js"

SCRIPT = """
import assert from "node:assert/strict";
import { createEnergyChart } from "./metrics.mjs";
const draw = async (row) => {
  let titles = [];
  const container = { replaceChildren: (...charts) => { titles = charts; } };
  globalThis.fetch = async () => ({ ok: true, json: async () => [{ step: 1, ...row }] });
  await createEnergyChart(container).update(1);
  return titles;
};
assert.deepEqual(await draw({ energy_mean: 9, health_mean: 8, alive_count: 2 }),
  ["Mean energy", "Mean health", "Agents alive"]);
assert.deepEqual(await draw({ energy_mean: null, health_mean: null, alive_count: 0 }), ["Agents alive"]);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js, which the CI runner has")
def test_a_world_without_agents_has_no_mean_charts(tmp_path):
    (tmp_path / "metrics.mjs").write_text(METRICS.read_text().replace("./line_chart.js", "./chart.mjs"))
    (tmp_path / "chart.mjs").write_text("export const lineChart = (title) => title;")
    (tmp_path / "test.mjs").write_text(SCRIPT)
    result = subprocess.run(["node", "test.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
