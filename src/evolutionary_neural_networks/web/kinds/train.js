// The trainer run kind: world-step metrics, food-v1 skill charts, and run controls.
import { $, esc, fmtNum, ago, seriesColor, toast } from "../dom.js";
import { api } from "../api.js";
import { state } from "../state.js";
import { go } from "../router.js";
import { chartBox, setChartData, createChartLink } from "../charts.js";
import { bindViewerButtons, refreshSnapshots } from "../viewer.js";
import { notesCard, bindNotes } from "../notes.js";
import { mountTiles } from "../tiles.js";

export const viewerHint = "Choose a saved step and click Show world to see the agents and the food.";
export const compareNote = "food-v1 skill and food of each brain type, by world step. Every run is scored on the same benchmark seeds.";
export const compareTitles = ["food-v1 skill", "food-v1 food eaten"];
export const compareCharts = [["Agents (all types)", "cmp-count", { yMin: 0 }], ["Food per agent per step", "cmp-fpa", { yMin: 0 }]];

const METRIC_CHARTS = [
  ["Agents of each type", "count"],
  ["Food per agent per step", "food_per_agent"],
  ["Mean energy", "energy"],
  ["Mean age", "age"],
  ["Births per step", "births"],
  ["Deaths per step", "deaths"],
];
let chartLink = createChartLink();

// greedy, random, and still are bench references, drawn as ref lines rather than series.
// Their food values are constant across bench rows; a skill reference line is drawn only
// where its skill values are constant too.
const REF_GROUPS = ["greedy", "random", "still"];
function benchVals(rows, key) {
  return (rows || []).filter((r) => Number.isFinite(r[key])).map((r) => r[key]);
}
function constantVal(rows, key) {
  const v = benchVals(rows, key);
  return v.length && v.every((x) => x === v[0]) ? v[0] : null;
}
function lastBenchVal(rows, key) {
  const v = benchVals(rows, key);
  return v.length ? v[v.length - 1] : null;
}
function foodRefLines(bench) {
  return REF_GROUPS.map((name) => {
    const value = constantVal(bench, `food_${name}`) ?? lastBenchVal(bench, `food_${name}`);
    return value !== null ? { value, label: name } : null;
  }).filter(Boolean);
}
function skillRefLines(bench) {
  return REF_GROUPS.map((name) => {
    const value = constantVal(bench, `skill_${name}`);
    return value !== null ? { value, label: name } : null;
  }).filter(Boolean);
}

export function sidebarProgress(r) {
  return r.end ? `${fmtNum(r.step)} / ${fmtNum(r.end)}` : fmtNum(r.step);
}
export function sidebarScore(r) {
  return r.bench ? r.brain_types.map((t) => r.bench[`skill_${t}`] !== undefined && r.bench[`skill_${t}`] !== null ? `${t} ${(+r.bench[`skill_${t}`]).toFixed(3)}` : "").filter(Boolean).join(", ") : "";
}
export function compareSeries(n, d, bench, rows, acc, i) {
  const first = i;
  const foragerHit = [...(bench || [])].reverse().find((r) => Number.isFinite(r.food_forager));
  const forager = foragerHit ? foragerHit.food_forager : null;
  for (const t of d.brain_types) {
    const color = seriesColor(i++), label = d.brain_types.length > 1 ? `${n} · ${t}` : n;
    acc["cmp-skill"].push({ name: label, color, markers: true,
      points: bench.map((r) => [r.step, r[`skill_${t}`] ?? null]) });
    // `forager` marks the food series for the compare view's relative-to-forager y mode.
    acc["cmp-food"].push({ name: label, color, markers: true,
      points: bench.map((r) => [r.step, r[`food_${t}`] ?? null]), ...(forager ? { forager } : {}) });
  }
  const color = seriesColor(first);
  acc["cmp-count"].push({ name: n, color, points: rows.map((r) => [r.step, r.num_agents]) });
  acc["cmp-fpa"].push({ name: n, color, points: rows.map((r) => [r.step, r.food_per_agent]) });
  // greedy/random/still become ref lines (see REF_GROUPS); the compare view dedupes them.
  acc.__refs = acc.__refs || {};
  for (const r of foodRefLines(bench)) {
    (acc.__refs["cmp-food"] ||= []).push({ ...r, ...(forager ? { forager } : {}) });
  }
  for (const r of skillRefLines(bench)) (acc.__refs["cmp-skill"] ||= []).push(r);
  return i;
}
export function renderShell(d) {
  chartLink = createChartLink();
  $("#main").innerHTML = `
    <div class="card">
      <div class="row"><h3 class="grow" style="margin:0">${esc(d.name)} <span class="badge" id="runBadge"></span></h3>
        <button id="editAs">Edit as new experiment</button>
        <span id="resumeBox" class="row" hidden><input id="resumeSteps" type="number" min="1" value="100000" style="width:110px" title="More world steps"><button id="resumeBtn">Continue</button></span>
        <button class="danger" id="stopBtn" hidden>Stop</button></div>
      <div class="muted" id="runLine" style="margin-top:6px"></div>
      <div class="progress"><div id="runProg" style="width:0"></div></div>
    </div>
    <div class="card" id="worldCard">
      <div class="row"><h3 class="grow" style="margin:0">World</h3>
        <select id="snapSel" title="Saved world states of this run"></select>
        <button class="primary" id="showWorld">Show world</button>
        <button id="stopWorld" hidden>Stop viewer</button></div>
      <div class="muted" id="worldLine" style="margin-top:6px"></div>
      <iframe id="worldFrame" hidden title="World viewer"></iframe>
    </div>
    <div class="charts">
      ${chartBox("food-v1 skill (0 = random, 1 = greedy)", "c-skill")}
      ${chartBox("food-v1 food eaten", "c-food")}
      ${METRIC_CHARTS.map(([t], i) => chartBox(t, `c-m${i}`)).join("")}
    </div>
    ${notesCard()}
    <div class="card"><h3>Trainer output</h3><pre id="log"></pre></div>
    <div class="card"><h3>Details</h3><div id="details"></div></div>`;
  bindNotes(d);
  $("#stopBtn").onclick = async () => {
    if (!confirm(`Stop ${d.name}? It saves a snapshot of its last step first.`)) return;
    try { await api(`/api/runs/${encodeURIComponent(d.name)}/stop`, {}); toast("Stopping…"); } catch (e) { toast(e.message, true); }
  };
  $("#resumeBtn").onclick = async () => {
    try {
      await api(`/api/runs/${encodeURIComponent(d.name)}/resume`, { steps: Number($("#resumeSteps").value) });
      toast("Continuing from the newest snapshot"); go("lists");
    } catch (e) { toast(e.message, true); }
  };
  bindViewerButtons(d, (snapshot) => ({ snapshot }), viewerHint);
  $("#editAs").onclick = () => {
    const launches = (state.view.detail?.run?.launches) || [];
    const options = structuredClone(launches.length ? launches[launches.length - 1].options : {});
    delete options.load;
    go("editor", { name: `${d.experiment || "run"}-v2`, description: `Based on ${d.name}`, options }, null);
  };
}
export function update(d, rows, bench, log) {
  state.view.detail = d;
  refreshSnapshots(d);
  const badge = $("#runBadge");
  badge.textContent = d.status; badge.className = `badge ${d.status}`;
  $("#stopBtn").hidden = d.status !== "running";
  $("#resumeBox").hidden = d.status === "running" || !d.snapshots.length || !d.from_dashboard;
  const last = rows[rows.length - 1];
  let line = `step ${fmtNum(d.step)}${d.end ? ` of ${fmtNum(d.end)}` : ""}`;
  if (rows.length > 1 && d.status === "running") {
    const a = rows[Math.max(0, rows.length - 6)], b = last;
    if (b.time && a.time && b.time > a.time) {
      const sps = (b.step - a.step) / (b.time - a.time);
      line += ` · ${fmtNum(sps)} steps/s`;
      if (d.end) line += ` · about ${fmtNum((d.end - d.step) / sps / 60, 1)} min left`;
    }
  }
  if (!rows.length && d.status === "running") {
    line = "starting: compiling the world and the food-v1 benchmark, which takes 1 to 3 minutes. The charts fill in after the first chunk of steps.";
  }
  if (d.time) line += ` · updated ${ago(d.time)}`;
  if (d.experiment) line += ` · experiment ${esc(d.experiment)}`;
  $("#runLine").innerHTML = line;
  $("#runProg").style.width = d.end ? `${Math.min(100, (100 * d.step) / d.end)}%` : "0";

  mountTiles($("#runTiles"), summaryTiles(d, rows, bench));
  const types = d.brain_types;
  const groups = bench.length ? Object.keys(bench[bench.length - 1]).filter((k) => k.startsWith("skill_")).map((k) => k.slice(6)) : [];
  const ordered = [...types.filter((t) => groups.includes(t)), ...groups.filter((g) => !types.includes(g))];
  const colorOf = (n) => seriesColor([...types, "random", "still", "greedy", "forager"].indexOf(n));
  const xOpts = { link: chartLink, xLabel: "world step" };
  const trainPts = (src, key) => src.filter((r) => Number.isFinite(r[key])).map((r) => [r.step, r[key]]);
  const skillGroups = ordered.filter((g) => !["random", "still", "greedy", "forager"].includes(g));
  const foodGroups = ordered.filter((g) => !REF_GROUPS.includes(g));
  setChartData("c-skill", { series: skillGroups.map((g) => ({ name: g, color: colorOf(g), markers: true,
    points: trainPts(bench, `skill_${g}`) })), refLines: skillRefLines(bench) },
    { ...xOpts, yLabel: "skill", yMin: 0 });
  setChartData("c-food", { series: foodGroups.map((g) => ({ name: g, color: colorOf(g), markers: true,
    points: trainPts(bench, `food_${g}`) })), refLines: foodRefLines(bench) },
    { ...xOpts, yLabel: "food eaten", yMin: 0 });
  METRIC_CHARTS.forEach(([title, key], i) => {
    setChartData(`c-m${i}`, { series: types.map((t) => ({ name: t, color: colorOf(t),
      points: trainPts(rows, `${key}_${t}`) })) },
      { ...xOpts, yLabel: title.toLowerCase(), yMin: key === "energy" || key === "age" ? null : 0 });
  });
  const pre = $("#log");
  const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8;
  pre.textContent = log || "(no output yet)";
  if (atEnd) pre.scrollTop = pre.scrollHeight;

  const launch = d.run.launches || [];
  const snap = d.snapshots[d.snapshots.length - 1];
  const cfg = d.config.config || {};
  $("#details").innerHTML = `<div class="kv">
    <div>Brain types</div><div>${esc(types.join(", ") || "–")}${d.config.shares ? ` (shares ${esc(JSON.stringify(d.config.shares))})` : ""}</div>
    <div>World</div><div>${esc(cfg.NUM_AGENTS ?? "–")} agents · ${esc(cfg.MAP_SIZE ?? "–")}×${esc(cfg.MAP_SIZE ?? "–")} map · seed ${esc(cfg.INIT_RNG ?? "–")}</div>
    <div>Launches</div><div>${launch.map((l) => `${new Date(l.time * 1000).toLocaleString()}: <code>${esc(l.argv.join(" "))}</code>`).join("<br>") || "not started from the dashboard"}</div>
    <div>Snapshots</div><div>${d.snapshots.length}${snap ? ` · newest <code>${esc(snap)}</code>` : ""}</div>
  </div>`;
}

// ----- Summary tiles (ADR 0008, section 3) -----
// Each tile reads only the detail, metric rows, and bench rows this update already received. Trainer
// bench rows carry food_<brain type> plus the random and forager references, but no network sizes and
// no fitness_max, so those tiles stay at the en dash until a row carries the fields.
const tileFinite = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
function tilePick(row, keys) {
  for (const k of keys) {
    const v = row ? tileFinite(row[k]) : null;
    if (v !== null) return v;
  }
  return null;
}
const tileSigned = (v) => `${v > 0 ? "+" : ""}${fmtNum(v, 1)}`;
function tileDrop(row, foodKey, directKeys, ablatedKeys) {
  const direct = tilePick(row, directKeys);
  if (direct !== null) return direct;
  const full = tilePick(row, [foodKey]);
  const ablated = tilePick(row, ablatedKeys);
  return full !== null && ablated !== null ? full - ablated : null;
}
function trainPace(d, rows) {
  const last = rows[rows.length - 1];
  if (!last || rows.length < 2) return "";
  const a = rows[Math.max(0, rows.length - 6)];
  if (!(last.time > a.time) || !(last.step > a.step)) return "";
  const sps = (last.step - a.step) / (last.time - a.time);
  let s = `${fmtNum(sps)} steps/s`;
  if (d.status === "running" && d.end && d.end > d.step) s += ` · ${fmtNum((d.end - d.step) / sps / 60, 1)} min left`;
  return s;
}
export function summaryTiles(d, rows, bench) {
  const types = d.brain_types || [];
  const primary = types.find((t) => bench.some((r) => tileFinite(r[`food_${t}`]) !== null)) || types[0] || null;
  const foodKey = primary ? `food_${primary}` : null;
  const valRows = foodKey ? bench.filter((r) => tileFinite(r[foodKey]) !== null) : [];
  const refs = (row) => {
    const out = [];
    const rand = tilePick(row, ["food_random", "val_random", "random_food"]);
    if (rand !== null) out.push(`random ${fmtNum(rand, 1)}`);
    const forage = tilePick(row, ["food_forager", "val_forager", "bench_forager", "held_out_forager"]);
    if (forage !== null) out.push(`forager ${fmtNum(forage, 1)}`);
    return out;
  };
  let best = null;
  for (const r of valRows) if (!best || r[foodKey] > best[foodKey]) best = r;
  const lastVal = valRows[valRows.length - 1] || null;
  const prevVal = valRows[valRows.length - 2] || null;
  const step = tileFinite(d.step) ?? 0;
  const typePart = types.length > 1 ? primary : null;
  const bestParts = best ? [typePart, `step ${fmtNum(best.step)}`, ...refs(best)].filter(Boolean) : [];
  const lastParts = [];
  if (lastVal) {
    const change = prevVal ? `${tileSigned(lastVal[foodKey] - prevVal[foodKey])} food vs previous check` : null;
    lastParts.push(change || `step ${fmtNum(lastVal.step)}`);
  }
  const fitRows = rows.slice(-50);
  const fitSpark = fitRows.map((r) => tileFinite(r.fitness_max));
  const fitLast = fitRows.length ? tileFinite(fitRows[fitRows.length - 1].fitness_max) : null;
  const hasFit = fitSpark.some((v) => v !== null);
  const sizeRows = bench.filter((r) => tilePick(r, ["conns_top_mean", "hidden_top_mean"]) !== null);
  const sizeLast = sizeRows[sizeRows.length - 1] || null;
  const sizeFirst = sizeRows[0] || null;
  const sizeValue = [];
  let sizeContext = "no network size in bench rows";
  if (sizeLast) {
    const c = tilePick(sizeLast, ["conns_top_mean"]);
    const h = tilePick(sizeLast, ["hidden_top_mean"]);
    if (c !== null) sizeValue.push(`${fmtNum(c, 1)} synapses`);
    if (h !== null) sizeValue.push(`${fmtNum(h, 1)} hidden`);
    sizeContext = `top genomes at step ${fmtNum(sizeLast.step)}`;
    if (sizeRows.length > 1) {
      const parts = [];
      const c0 = tilePick(sizeFirst, ["conns_top_mean"]);
      if (c0 !== null && c !== null) parts.push(`synapses ${tileSigned(c - c0)}`);
      const h0 = tilePick(sizeFirst, ["hidden_top_mean"]);
      if (h0 !== null && h !== null) parts.push(`hidden ${tileSigned(h - h0)}`);
      if (parts.length) sizeContext = `${parts.join(" · ")} vs step ${fmtNum(sizeFirst.step)}`;
    }
  }
  const socialSeq = [...bench.slice().reverse(), ...rows.slice().reverse()];
  let social = null;
  for (const row of socialSeq) {
    const zero = tileDrop(
      row, foodKey, ["msg_zero_drop"], ["food_msg_zero", "msg_zero_food", "food_top_msg_zero"],
    );
    const shuffled = tileDrop(
      row, foodKey, ["msg_shuffled_drop"], ["food_msg_shuffled", "msg_shuffled_food", "food_top_msg_shuffled"],
    );
    if (zero !== null || shuffled !== null) {
      social = { zero, shuffled };
      break;
    }
  }
  const socialParts = [];
  if (social) {
    if (social.zero !== null) socialParts.push(`zero ${fmtNum(social.zero, 1)}`);
    if (social.shuffled !== null) socialParts.push(`shuffled ${fmtNum(social.shuffled, 1)}`);
  }
  return [
    {
      label: "Step",
      value: d.end ? `${fmtNum(step)} / ${fmtNum(d.end)}` : fmtNum(step),
      context: trainPace(d, rows),
      progress: d.end ? Math.min(1, step / d.end) : null,
    },
    {
      label: "Best validation",
      value: best ? `${fmtNum(best[foodKey], 1)} food` : "–",
      context: best ? bestParts.join(" · ") : "no validation yet",
    },
    {
      label: "Last validation",
      value: lastVal ? `${fmtNum(lastVal[foodKey])} food` : "–",
      context: lastVal ? lastParts.join(" · ") : "no validation yet",
    },
    {
      label: "Training fitness",
      value: fitLast !== null ? fmtNum(fitLast, 1) : "–",
      context: hasFit ? `last ${fitRows.length} metric rows` : "no fitness_max in metric rows",
      spark: hasFit ? fitSpark : [],
    },
    { label: "Network", value: sizeValue.length ? sizeValue.join(" · ") : "–", context: sizeContext },
    social
      ? { label: "Social effect", value: `${socialParts.join(" · ")} food`, context: "food drop vs full validation" }
      : { label: "Social effect", value: "no ablation yet", context: "needs an ablation run" },
  ];
}
