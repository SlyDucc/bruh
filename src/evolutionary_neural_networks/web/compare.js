// The compare view: one set of charts for the checked runs, with series supplied by each run's kind.
import { $, toast } from "./dom.js";
import { api } from "./api.js";
import { state, stopPolling } from "./state.js";
import { renderSidebar } from "./sidebar.js";
import { chartBox, drawChart } from "./charts.js";
import { KINDS, kindOf } from "./kinds/index.js";

const MIXED_NOTE = "Trainer runs are by world step; evolution search runs are by generation, with the top genomes' validation skill and food.";

export async function openCompare(names) {
  stopPolling();
  state.view = { kind: "compare" };
  renderSidebar();
  const present = new Set(names.map((n) => kindOf(state.runs.find((r) => r.name === n)?.kind)));
  const kinds = Object.values(KINDS).filter((k) => present.has(k));
  const note = kinds.length > 1 ? MIXED_NOTE : kinds[0].compareNote;
  const [skillTitle, foodTitle] = kinds[kinds.length - 1].compareTitles;
  const extra = kinds.flatMap((k) => k.compareCharts);
  $("#main").innerHTML = `<div class="card"><h3>Comparing ${names.length} run${names.length > 1 ? "s" : ""}</h3>
    <div class="muted">${note}</div></div>
    <div class="charts">${chartBox(skillTitle, "cmp-skill")}${chartBox(foodTitle, "cmp-food")}${
      extra.map(([title, id]) => chartBox(title, id)).join("")}</div>`;
  const draw = async () => {
    const data = await Promise.all(names.map(async (n) => {
      const enc = encodeURIComponent(n);
      const [d, bench, rows] = await Promise.all([api(`/api/runs/${enc}`), api(`/api/runs/${enc}/bench`), api(`/api/runs/${enc}/metrics`)]);
      return { n, d, bench, rows };
    }));
    if (state.view?.kind !== "compare") return;
    const charts = [["", "cmp-skill", { yMin: 0 }], ["", "cmp-food", { yMin: 0 }], ...extra];
    // Every kind's charts get a list: a run's kind can change after the view opened (its canvas is then missing).
    const all = [...charts, ...Object.values(KINDS).flatMap((k) => k.compareCharts)];
    const acc = Object.fromEntries(all.map(([, id]) => [id, []]));
    let i = 0;
    for (const { n, d, bench, rows } of data) i = kindOf(d.kind).compareSeries(n, d, bench, rows, acc, i);
    for (const [, id, opts] of charts) drawChart(id, acc[id], opts);
  };
  try { await draw(); } catch (e) { toast(e.message, true); }
  state.timer = setInterval(() => draw().catch(() => {}), 10000);
}
