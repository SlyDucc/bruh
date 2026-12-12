// The compare view: one set of SVG charts for the checked runs, with series supplied by each
// run's kind. Each run keeps its colour slot. The y-mode toggle switches between raw values
// and values relative to forager (forager = 1.0): a food series that carries its run's forager
// value is divided by it; a series without a forager reference stays unchanged.
import { $, toast } from "./dom.js";
import { api } from "./api.js";
import { state, stopPolling } from "./state.js";
import { renderSidebar } from "./sidebar.js";
import { chartBox, setChartData, destroyCharts, createChartLink } from "./charts.js";
import { KINDS, kindOf } from "./kinds/index.js";

const MIXED_NOTE = "Trainer runs are by world step; evolution search runs are by generation, "
  + "with the top genomes' validation skill and food.";

function scaled(series, mode) {
  if (mode !== "relative") return series;
  return series.map((s) => (s.forager && Number.isFinite(s.forager) && s.forager !== 0
    ? { ...s, points: (s.points || []).map(([x, y]) =>
        [x, y === null || y === undefined || !Number.isFinite(y) ? y : y / s.forager]) }
    : s));
}

// The chart list for one render: the two headline charts plus the kinds' extra charts.
function compareChartList(extra) {
  return [["cmp-skill", { yMin: 0, yLabel: "skill" }],
    ["cmp-food", { yMin: 0, yLabel: "food eaten" }], ...extra.map(([, id, o]) => [id, o || {}])];
}

// Draws every compare chart from the fetched run data held on the view state.
function renderCompare(view, data) {
  if (!data || state.view?.kind !== "compare") return;
  const foodLabel = view.mode === "relative" ? "food (relative to forager)" : "food eaten";
  const charts = compareChartList(view.extra)
    .map(([id, o]) => [id, id === "cmp-food" ? { ...o, yLabel: foodLabel } : o]);
  // Every kind's charts get a list: a run's kind can change after the view opened (its host is then missing).
  // charts entries are [id, opts] and compareCharts entries are [title, id], so each shape
  // is destructured on its own; destructuring the mixed list as [, id] took opts as the key.
  const ids = [...charts.map(([id]) => id),
    ...Object.values(KINDS).flatMap((k) => k.compareCharts.map(([, id]) => id))];
  const acc = Object.fromEntries(ids.map((id) => [id, []]));
  acc.__refs = {};
  let i = 0;
  for (const { n, d, bench, rows } of data) i = kindOf(d.kind).compareSeries(n, d, bench, rows, acc, i);
  for (const [id, o] of charts) {
    const opts = o;
    // Relative mode scales the food chart only; skill and the extra charts stay raw.
    const series = id === "cmp-food" ? scaled(acc[id] || [], view.mode) : acc[id] || [];
    const seen = new Set();
    const refLines = (acc.__refs?.[id] || []).filter((r) => {
      const key = `${r.label}|${r.value}|${r.forager ?? ""}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    }).map((r) => (view.mode === "relative" && id === "cmp-food" && r.forager
      ? { value: r.value / r.forager, label: r.label } : { value: r.value, label: r.label }));
    setChartData(id, { series, refLines }, { link: view.link, xLabel: view.xLabel, ...opts });
  }
}

// Fetches every compared run's detail, bench, and metric rows, then re-renders.
async function drawCompare(view) {
  const data = await Promise.all(view.names.map(async (n) => {
    const enc = encodeURIComponent(n);
    const [d, bench, rows] = await Promise.all([api(`/api/runs/${enc}`),
      api(`/api/runs/${enc}/bench`), api(`/api/runs/${enc}/metrics`)]);
    return { n, d, bench, rows };
  }));
  view.lastData = data;
  renderCompare(view, data);
}

export async function openCompare(names) {
  stopPolling();
  destroyCharts();
  state.view = { kind: "compare" };
  renderSidebar();
  const present = new Set(names.map((n) => kindOf(state.runs.find((r) => r.name === n)?.kind)));
  const kinds = Object.values(KINDS).filter((k) => present.has(k));
  const note = kinds.length > 1 ? MIXED_NOTE : kinds[0].compareNote;
  const [skillTitle, foodTitle] = kinds[kinds.length - 1].compareTitles;
  const extra = kinds.flatMap((k) => k.compareCharts);
  const xLabel = kinds.length === 1 && kinds[0] === KINDS.train ? "world step" : "generation";
  const view = { names, extra, xLabel, link: createChartLink(), mode: "raw", lastData: null };
  $("#main").innerHTML = `<div class="card"><h3>Comparing ${names.length} run${names.length > 1 ? "s" : ""}</h3>
    <div class="muted">${note}</div>
    <div class="row" style="margin-top:8px"><label class="muted" for="cmpYMode">Y axis</label>
    <select id="cmpYMode" title="Raw values, or values relative to forager (forager = 1.0)">
    <option value="raw">raw</option><option value="relative">relative to forager</option></select></div></div>
    <div class="charts">${chartBox(skillTitle, "cmp-skill")}${chartBox(foodTitle, "cmp-food")}${
      extra.map(([title, id]) => chartBox(title, id)).join("")}</div>`;
  $("#cmpYMode")?.addEventListener("change", (ev) => { view.mode = ev.target.value; renderCompare(view, view.lastData); });
  try { await drawCompare(view); } catch (e) { toast(e.message, true); }
  state.timer = setInterval(() => drawCompare(view).catch(() => {}), 10000);
}
