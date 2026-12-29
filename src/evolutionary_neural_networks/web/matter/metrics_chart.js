// Poll `/api/history` for the active world and draw the agent charts on the Metrics page.
import { lineChart } from "./line_chart.js";

const STEP_AXIS = { unit: "step", short: "step" };
const EMPTY_TEXT = "Run or step the world to record agent values.";
// One chart for each value, because the units differ.
const CHARTS = [["Mean energy", "energy", "energy_mean"], ["Mean health", "health", "health_mean"],
  ["Agents alive", "alive", "alive_count"]];
const POLL_MS = 400;
const MAX_ROWS = 2000; // Match the server's default history deque length (viewer/matter_sim.py).

export function createEnergyChart(container) {
  let rows = [], lastStep = -1, drawn = "", inFlight = false, lastPoll = 0, generation = 0;
  let timer = null, pending = false, lastSeenStep = null, inspecting = false;

  // Keep the selected step under the pointer while new samples accumulate.
  container?.addEventListener?.("pointermove", event => {
    const overChart = Boolean(event.target.closest("svg"));
    if (inspecting === overChart) return;
    inspecting = overChart;
    if (!inspecting) render();
  });
  function release() {
    inspecting = false;
    render();
  }
  container?.addEventListener?.("pointerleave", release);
  container?.addEventListener?.("pointercancel", release);

  function render() {
    if (!container || inspecting) return;
    if (!rows.some(row => CHARTS.some(([, , key]) => row[key] != null))) {
      container.className = "muted";
      container.textContent = EMPTY_TEXT;
      drawn = "empty";
      return;
    }
    const stamp = `${rows.length}:${rows[0].step}:${lastStep}`;
    if (stamp === drawn) return;
    drawn = stamp;
    const steps = rows.map(row => row.step);
    container.className = "";
    // A world without agents has a count, but no mean values.
    const shown = CHARTS.filter(([, , key]) => rows.some(row => row[key] != null));
    container.replaceChildren(...shown.map(([title, name, key]) => (
      lineChart(title, steps, [{ name, values: rows.map(row => row[key] ?? null) }], STEP_AXIS))));
  }

  function clearTimer() {
    if (timer !== null) { clearTimeout(timer); timer = null; }
  }

  function schedule(delayMs) {
    if (timer !== null) return;
    const seq = generation;
    timer = setTimeout(() => {
      timer = null;
      if (seq === generation) void update(lastSeenStep);
    }, Math.max(0, delayMs));
  }

  function reset() {
    generation += 1;
    clearTimer();
    inFlight = false;
    pending = false;
    lastSeenStep = null;
    inspecting = false;
    rows = [];
    lastStep = -1;
    drawn = "";
    lastPoll = 0;
    render();
  }

  function applyIncoming(incoming, since) {
    const merged = since < 0 ? incoming : rows.concat(incoming);
    rows = merged.length > MAX_ROWS ? merged.slice(-MAX_ROWS) : merged;
    lastStep = rows.at(-1).step;
    render();
  }

  async function update(step, force = false) {
    if (!container) return;
    if (typeof step === "number") {
      // History can run ahead of snapshots while the simulation plays (test_page_data.py).
      if (lastSeenStep !== null && step < lastSeenStep) reset();
      lastSeenStep = step;
    }
    const elapsed = Date.now() - lastPoll;
    if (!force && inFlight) { pending = true; return; }
    if (!force && elapsed < POLL_MS) { schedule(POLL_MS - elapsed); return; }
    clearTimer();
    pending = false;
    inFlight = true;
    lastPoll = Date.now();
    const seq = generation, since = lastStep;
    try {
      const response = await fetch(`/api/history?since=${since}`, { cache: "no-store" });
      if (!response.ok || seq !== generation) return;
      const incoming = await response.json();
      if (seq !== generation || !Array.isArray(incoming) || !incoming.length) {
        if (!drawn) render();
        return;
      }
      applyIncoming(incoming, since);
    } catch { /* Transient disconnect; the status bar reports it. */ }
    finally {
      if (seq === generation) {
        inFlight = false;
        if (pending) { pending = false; schedule(POLL_MS - (Date.now() - lastPoll)); }
      }
    }
  }

  return { reset, update };
}
