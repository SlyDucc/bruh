// The trainer run kind: world-step metrics, food-v1 skill charts, and run controls.
import { $, esc, fmtNum, ago, seriesColor, toast } from "../dom.js";
import { api } from "../api.js";
import { state } from "../state.js";
import { go } from "../router.js";
import { chartBox, drawChart } from "../charts.js";
import { bindViewerButtons, refreshSnapshots } from "../viewer.js";
import { notesCard, bindNotes } from "../notes.js";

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
export function sidebarProgress(r) {
  return r.end ? `${fmtNum(r.step)} / ${fmtNum(r.end)}` : fmtNum(r.step);
}
export function sidebarScore(r) {
  return r.bench ? r.brain_types.map((t) => r.bench[`skill_${t}`] !== undefined && r.bench[`skill_${t}`] !== null ? `${t} ${(+r.bench[`skill_${t}`]).toFixed(3)}` : "").filter(Boolean).join(", ") : "";
}
export function compareSeries(n, d, bench, rows, acc, i) {
  const first = i;
  for (const t of d.brain_types) {
    const color = seriesColor(i++), label = d.brain_types.length > 1 ? `${n} · ${t}` : n;
    acc["cmp-skill"].push({ name: label, color, points: bench.map((r) => [r.step, r[`skill_${t}`] ?? null]) });
    acc["cmp-food"].push({ name: label, color, points: bench.map((r) => [r.step, r[`food_${t}`] ?? null]) });
  }
  const color = seriesColor(first);
  acc["cmp-count"].push({ name: n, color, points: rows.map((r) => [r.step, r.num_agents]) });
  acc["cmp-fpa"].push({ name: n, color, points: rows.map((r) => [r.step, r.food_per_agent]) });
  return i;
}
export function renderShell(d) {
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

  const types = d.brain_types;
  const groups = bench.length ? Object.keys(bench[bench.length - 1]).filter((k) => k.startsWith("skill_")).map((k) => k.slice(6)) : [];
  const ordered = [...types.filter((t) => groups.includes(t)), ...groups.filter((g) => !types.includes(g))];
  const colorOf = (n) => seriesColor([...types, "random", "still", "greedy", "forager"].indexOf(n));
  drawChart("c-skill", ordered.filter((g) => !["random", "still", "greedy", "forager"].includes(g)).map((g) => ({ name: g, color: colorOf(g), points: bench.map((r) => [r.step, r[`skill_${g}`]]) })), { yMin: 0 });
  drawChart("c-food", ordered.map((g) => ({ name: g, color: colorOf(g), points: bench.map((r) => [r.step, r[`food_${g}`]]) })), { yMin: 0 });
  METRIC_CHARTS.forEach(([, key], i) => {
    drawChart(`c-m${i}`, types.map((t) => ({ name: t, color: colorOf(t), points: rows.map((r) => [r.step, r[`${key}_${t}`]]) })), { yMin: key === "energy" || key === "age" ? null : 0 });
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
