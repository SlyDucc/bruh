// Poll the history rows of the selected evolution run and show them as training progress charts.
import { lineChart } from "./line_chart.js";

const $ = id => document.getElementById(id);

// Explicit series keep training colors stable when held-out evaluations arrive later.
const PANELS = [
  { title: "Memory score", names: { memory_score: "training", eval_memory_score: "held out" } },
  {
    title: "Fitness", keys: /^fitness_/, strip: /^fitness_/,
    names: { fitness_mean: "training mean", eval_fitness_mean: "held-out mean", fitness_best: "training best" },
  },
  { title: "Paired coverage", names: { paired_coverage: "training", eval_paired_coverage: "held out" } },
  {
    title: "Hidden neurons",
    names: { hidden_mean: "active mean", hidden_max: "active max", hidden_capacity: "capacity" },
  },
  { title: "Food in training", keys: /^((pre|post)_)?food_(best|mean)$/, strip: /^food_/ },
  { title: "Held-out food", keys: /^(eval|val|holdout)_(food|pre|post|pop_food)_/, strip: /^(eval|val)_(food_)?/ },
  { title: "Competition", keys: /^eval_competitive_rank$/, strip: /^eval_/ },
  { title: "Survival", keys: /^(alive_frac|survival_\d+|eval_(pop_)?alive_frac)$/, strip: /^survival_|_frac$/ },
  { title: "Task success in training", keys: /^train_.*_frac$/, strip: /^train_|_frac$/ },
  { title: "Task success held out", keys: /^(eval|val)_.*_(frac|accuracy)$/, strip: /^(eval|val)_|_frac$/ },
  { title: "Synapses", keys: /^synapses_/, strip: /^synapses_/ },
];
const MAX_SERIES = 8; // The page has eight series colors (css/tokens.css).

function label(key, strip) {
  const text = key.replace(new RegExp(strip, "g"), "").replaceAll("_", " ");
  return text.replace("plastic", "learning on").replace("knockout", "learning off");
}

// A key belongs to the first panel that matches it, so the food and survival panels win over the task panels.
function panels(rows) {
  const free = new Set(rows.flatMap(Object.keys));
  return PANELS.map(panel => {
    const named = Object.keys(panel.names ?? {}).filter(key => free.has(key));
    named.forEach(key => free.delete(key));
    const keys = named.concat([...free].filter(key => panel.keys?.test(key)).sort());
    keys.forEach(key => free.delete(key));
    const series = keys
      .map(key => ({
        name: panel.names?.[key] ?? label(key, panel.strip),
        values: rows.map(row => row[key] ?? null),
      }))
      .filter(s => s.values.some(v => v != null))
      .slice(0, MAX_SERIES);
    return { title: panel.title, series };
  }).filter(panel => panel.series.length);
}

function duration(seconds) {
  if (seconds < 90) return Math.round(seconds) + " s";
  const minutes = Math.round(seconds / 60);
  return minutes < 90 ? minutes + " min" : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

function summary(rows, run) {
  const last = rows.at(-1), parts = [rows.length + (rows.length === 1 ? " generation" : " generations") + " logged"];
  if (last.elapsed_s == null) return parts[0];
  parts.push(duration(last.elapsed_s) + " elapsed");
  // A run that started again logs a smaller elapsed time, and then the rows give no pace.
  const steady = rows.every((row, i) => i === 0 || row.elapsed_s >= rows[i - 1].elapsed_s);
  if (rows.length < 2 || !steady) return parts.join(" · ");
  const pace = (last.elapsed_s - rows[0].elapsed_s) / (rows.length - 1);
  parts.push(duration(pace) + " per generation");
  const left = run.gens - 1 - last.gen;
  if (run.state === "running" && left > 0) parts.push(`about ${duration(left * pace)} left`);
  return parts.join(" · ");
}

function render(rows, run) {
  const empty = run ? "This run has no logged generations yet." : "Choose a run to see its progress.";
  $("monitor-summary").textContent = rows.length ? summary(rows, run) : empty;
  // A run that started again in the same folder repeats generation numbers. The row order then gives the x axis.
  const ordered = rows.every((row, i) => row.gen != null && (i === 0 || row.gen > rows[i - 1].gen));
  const gens = rows.map((row, i) => (ordered ? row.gen : i));
  $("monitor-charts").replaceChildren(...panels(rows).map(panel => lineChart(panel.title, gens, panel.series)));
}

// Returns `update(run)`. Call it when the selected run changes and at each refresh; it fetches only the new rows.
export function createMonitor(request) {
  let id = null, offset = 0, rows = [], drawn = -1;
  return async function update(run) {
    if (run?.id !== id) {
      [id, offset, rows, drawn] = [run?.id ?? null, 0, [], -1];
      render([], run);
    }
    if (!run) return;
    const data = await request("metrics", { id, offset });
    if (run.id !== id || data.start !== offset && data.start !== 0) return;
    rows = data.start === 0 ? data.rows : rows.concat(data.rows);
    offset = data.next;
    // A redraw drops the hover readout, so draw only when the rows or the run state changed.
    const stamp = rows.length + run.state;
    if (stamp !== drawn) render(rows, run);
    drawn = stamp;
  };
}
