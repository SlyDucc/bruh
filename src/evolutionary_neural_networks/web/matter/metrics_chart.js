// Poll `/api/history` for the active world and draw the mean agent energy chart on the Metrics page.
import { lineChart } from "./line_chart.js";

const STEP_AXIS = { unit: "step", short: "step" };
const EMPTY_TEXT = "Run or step the world to record energy.";
const POLL_MS = 400;

export function createEnergyChart(container) {
  let rows = [], lastStep = -1, drawn = -1, inFlight = false, lastPoll = 0, generation = 0;

  function render() {
    if (!container) return;
    const valid = rows.filter(row => row.energy_mean != null);
    if (!valid.length) {
      container.className = "muted";
      container.textContent = EMPTY_TEXT;
      drawn = 0;
      return;
    }
    const stamp = rows.length + ":" + lastStep;
    if (stamp === drawn) return;
    drawn = stamp;
    const steps = rows.map(row => row.step);
    const values = rows.map(row => row.energy_mean ?? null);
    container.className = "";
    container.replaceChildren(lineChart("Mean energy", steps, [{ name: "energy", values }], STEP_AXIS));
  }

  function reset() {
    generation += 1;
    rows = [];
    lastStep = -1;
    drawn = -1;
    lastPoll = 0;
    render();
  }

  async function update(step, force = false) {
    if (!container) return;
    if (typeof step === "number" && lastStep >= 0 && step < lastStep) reset();
    const now = Date.now();
    if (!force && (inFlight || now - lastPoll < POLL_MS)) return;
    inFlight = true;
    lastPoll = now;
    const seq = generation;
    const since = lastStep;
    try {
      const response = await fetch(`/api/history?since=${since}`, { cache: "no-store" });
      if (!response.ok || seq !== generation) return;
      const incoming = await response.json();
      if (seq !== generation || !Array.isArray(incoming) || !incoming.length) {
        if (drawn === -1) render();
        return;
      }
      rows = since < 0 ? incoming : rows.concat(incoming);
      lastStep = rows.at(-1).step;
      render();
    } catch { /* Transient disconnect; the status bar reports it. */ }
    finally { inFlight = false; }
  }

  return { reset, update };
}
