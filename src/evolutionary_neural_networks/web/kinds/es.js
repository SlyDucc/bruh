// The evolution search run kind: one row per generation, validation scores, and the arena viewer.
import { $, esc, fmtNum, ago, seriesColor } from "../dom.js";
import { state } from "../state.js";
import { chartBox, drawChart } from "../charts.js";
import { bindViewerButtons } from "../viewer.js";
import { notesCard, bindNotes } from "../notes.js";

export const viewerHint = "Choose a genome file, a genome (0 = best) and a benchmark seed, and click Watch arena to see the agents in an episode.";
export const compareNote = "Validation skill and food of the top genomes, by generation. Runs on different benchmarks are not comparable.";
export const compareTitles = ["Skill", "Food eaten"];
export const compareCharts = [["Best training fitness", "cmp-fit"]];

// A run of evolutionary_neural_networks.es: one log.jsonl row for each generation, with validation scores
// (skill_*, food_*) every bench_every generations. The dashboard only shows these runs.
export function sidebarProgress(r) {
  return "gen " + (r.end ? `${fmtNum(r.step)} / ${fmtNum(r.end)}` : fmtNum(r.step));
}
export function sidebarScore(r) {
  return r.skill === null || r.skill === undefined ? "" : (+r.skill).toFixed(2);
}
const humanize = (k) => {
  const s = String(k).replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};
export function compareSeries(n, d, bench, rows, acc, i) {
  const color = seriesColor(i++);
  acc["cmp-skill"].push({ name: n, color, points: bench.map((r) => [r.step, r.skill_top ?? null]) });
  acc["cmp-food"].push({ name: n, color, points: bench.map((r) => [r.step, r.food_top ?? null]) });
  acc["cmp-fit"].push({ name: n, color, points: rows.map((r) => [r.step, r.fitness_max ?? null]) });
  return i;
}
export function renderShell(d) {
  $("#main").innerHTML = `
    <div class="card">
      <div class="row"><h3 class="grow run-title" style="margin:0">${esc(d.name)} <span class="badge" id="runBadge"></span></h3></div>
      <div class="muted" id="runLine" style="margin-top:6px"></div>
      <div class="progress"><div id="runProg" style="width:0"></div></div>
    </div>
    <div class="card" id="worldCard">
      <div class="row"><h3 class="grow" style="margin:0">Arena</h3>
        <select id="snapSel" title="Genome file: genomes-best.npz has the elites of the best validation check, genomes.npz the last ones"></select>
        <label class="muted" for="arenaRank">genome</label><input id="arenaRank" type="number" min="0" value="0" style="width:70px" title="Rank in the file (0 = best)">
        <label class="muted" for="arenaSeed">seed</label><input id="arenaSeed" type="number" min="0" value="0" style="width:90px" title="Benchmark seed of the episode">
        <button class="primary" id="showWorld">Watch arena</button>
        <button id="stopWorld" hidden>Stop viewer</button></div>
      <div class="muted" id="worldLine" style="margin-top:6px"></div>
      <iframe id="worldFrame" hidden title="Arena viewer"></iframe>
    </div>
    <div class="charts">
      ${chartBox("Validation skill (top genomes)", "e-skill")}
      ${chartBox("Validation food eaten", "e-food")}
      ${chartBox("Training fitness", "e-fit")}
      ${chartBox("Network size (top genomes)", "e-size")}
    </div>
    ${notesCard()}
    <div class="card"><h3>Search output (es.log)</h3><pre id="log"></pre></div>
    <div class="card"><h3>Details</h3><div id="details"></div></div>`;
  bindNotes(d);
  bindViewerButtons(d, (snapshot) => ({ snapshot, rank: Number($("#arenaRank").value), seed: Number($("#arenaSeed").value) }), viewerHint);
}
export function update(d, rows, bench, log) {
  state.view.detail = d;
  const sel = $("#snapSel");
  if (sel.dataset.list !== d.genome_files.join("|")) {
    sel.dataset.list = d.genome_files.join("|");
    sel.innerHTML = d.genome_files.map((f) => `<option value="${esc(f)}">${esc(f.split("/").pop())}</option>`).join("");
    $("#showWorld").disabled = !d.genome_files.length;
    if (!d.genome_files.length) $("#worldLine").textContent = "This run has no genome file yet. The search writes genomes.npz while it runs.";
  }
  const badge = $("#runBadge");
  badge.textContent = d.status; badge.className = `badge ${d.status}`;
  const args = d.config.args || {};
  let line = `generation ${fmtNum(d.step)}${d.end ? ` of ${fmtNum(d.end)}` : ""}`;
  const last = rows[rows.length - 1];
  if (d.status === "running" && rows.length > 1) {
    const a = rows[Math.max(0, rows.length - 6)];
    if (last.launch === a.launch && last.sec > a.sec) {
      const spg = (last.sec - a.sec) / (last.step - a.step);
      line += ` · ${fmtNum(spg, 1)} s/generation`;
      if (d.end) line += ` · about ${fmtNum(((d.end - d.step) * spg) / 60, 1)} min left`;
    }
  }
  if (d.time) line += ` · updated ${ago(d.time)}`;
  if (args.benchmark) line += ` · benchmark ${esc(args.benchmark)}`;
  line += " · evolution search (read only)";
  $("#runLine").innerHTML = line;
  $("#runProg").style.width = d.end ? `${Math.min(100, (100 * d.step) / d.end)}%` : "0";

  const pick = (src, keys) => keys.filter((k) => src.some((r) => r[k] !== undefined && r[k] !== null))
    .map((k, i) => ({ name: k, color: seriesColor(i), points: src.filter((r) => r[k] !== undefined).map((r) => [r.step, r[k]]) }));
  drawChart("e-skill", pick(bench, ["skill_top", "skill_best", "skill_rank0", "bench_skill_top", "skill_top_learning_off"]), { yMin: 0 });
  drawChart("e-food", pick(bench, ["food_top", "food_best", "food_rank0", "val_forager", "bench_food_top"]), { yMin: 0 });
  drawChart("e-fit", pick(rows, ["fitness_max", "fitness_elites", "fitness_mean"]));
  drawChart("e-size", pick(bench, ["conns_top_mean", "hidden_top_mean"]), { yMin: 0 });
  const pre = $("#log");
  const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8;
  pre.textContent = log || "(this run has no es.log)";
  if (atEnd) pre.scrollTop = pre.scrollHeight;

  const set = Object.entries(args).filter(([k, v]) => v !== null && v !== false && k !== "out");
  const src = d.config.source || {};
  $("#details").innerHTML = `<div class="kv">
    <div>Directory</div><div><code>runs/${esc(d.name)}</code></div>
    <div>Start</div><div>${esc(Object.entries(src).map(([k, v]) => `${humanize(k)} ${v}`).join(", ") || "–")}</div>
    ${set.map(([k, v]) => `<div>${esc(humanize(k))}</div><div>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</div>`).join("")}
  </div>`;
}
