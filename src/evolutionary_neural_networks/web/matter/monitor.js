// Poll the history rows of the selected evolution run, and of one run to compare, and draw the progress charts.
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
    title: "Energy reserve after the first change",
    names: { post_energy_frac: "training", eval_post_energy_frac: "held out" },
  },
  {
    title: "Share of meals with the highest food value",
    names: { post_best_food_frac: "training", eval_post_best_food_frac: "held out" },
  },
  {
    title: "Meals after the first change",
    names: { post_meals: "training", eval_post_meals: "held out" },
  },
  {
    title: "Survived to the first change",
    names: { reached_change_frac: "training", eval_reached_change_frac: "held out" },
  },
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

const inOrder = rows => rows.every((row, i) => row.gen != null && (i === 0 || row.gen > rows[i - 1].gen));

// Join two runs on one generation axis. A dashed line has the color of the same value in the selected run.
function compared(rows, otherRows) {
  const gens = [...new Set([...rows, ...otherRows].map(row => row.gen))].sort((a, b) => a - b);
  const align = source => {
    const byGen = new Map(source.map(row => [row.gen, row]));
    return gens.map(gen => byGen.get(gen) ?? {});
  };
  const others = new Map(panels(align(otherRows)).map(panel => [panel.title, panel.series]));
  const joined = panels(align(rows)).map(({ title, series }) => {
    const twins = (others.get(title) ?? []).map(s => ({ ...s, slot: series.findIndex(own => own.name === s.name) }));
    return { title, series: [...series,
      ...twins.filter(s => s.slot >= 0).map(s => ({ ...s, name: s.name + " (compared)", dashed: true }))] };
  });
  return { gens, joined };
}

// Say why a chosen run is not on the charts.
function gap(rows, otherRows) {
  if (!otherRows.length) return " · the compared run has no logged generations yet";
  if (inOrder(rows) && inOrder(otherRows)) return "";
  return " · these runs cannot share the charts, because one of them started again in the same folder";
}

function render(rows, run, otherRows, comparing = false) {
  const empty = run ? "This run has no logged generations yet." : "Choose a run to see its progress.";
  $("monitor-summary").textContent = rows.length ? summary(rows, run) + (comparing ? gap(rows, otherRows) : "") : empty;
  // A run that started again in the same folder repeats generation numbers. The row order then gives the x axis.
  const ordered = inOrder(rows);
  if (rows.length && otherRows.length && ordered && inOrder(otherRows)) {
    const { gens, joined } = compared(rows, otherRows);
    $("monitor-charts").replaceChildren(...joined.map(panel => lineChart(panel.title, gens, panel.series)));
    return;
  }
  const gens = rows.map((row, i) => (ordered ? row.gen : i));
  $("monitor-charts").replaceChildren(...panels(rows).map(panel => lineChart(panel.title, gens, panel.series)));
}

// Hold the history rows of one run, and fetch only the new ones.
function createFeed(request) {
  const feed = { id: null, rows: [], offset: 0 };
  feed.load = async id => {
    if (id !== feed.id) Object.assign(feed, { id, rows: [], offset: 0 });
    if (id === null) return;
    const { offset } = feed, data = await request("metrics", { id, offset });
    if (id !== feed.id || offset !== feed.offset) return; // A later call already changed the feed.
    feed.rows = data.start === 0 ? data.rows : feed.rows.concat(data.rows);
    feed.offset = data.next;
  };
  return feed;
}

// Returns `update(run, otherId)`. Call it when a selected run changes and at each refresh.
export function createMonitor(request) {
  const main = createFeed(request), other = createFeed(request);
  let drawn = null;
  return async function update(run, otherId = null) {
    if ((run?.id ?? null) !== main.id) { render([], run, []); drawn = null; }
    await Promise.all([main.load(run?.id ?? null), other.load(otherId)]);
    if (!run || run.id !== main.id || otherId !== other.id) return;
    // A redraw drops the hover readout, so draw only when the rows or the run state changed.
    const stamp = [main.id, main.offset, run.state, other.id, other.offset].join();
    if (stamp !== drawn) render(main.rows, run, other.rows, otherId !== null);
    drawn = stamp;
  };
}
