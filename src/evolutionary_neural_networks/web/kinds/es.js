// The evolution search run kind: one row per generation, validation scores, and the arena viewer.
import { $, esc, fmtNum, ago, seriesColor } from "../dom.js";
import { state } from "../state.js";
import { chartBox, drawChart } from "../charts.js";
import { bindViewerButtons } from "../viewer.js";
import { notesCard, bindNotes } from "../notes.js";
import { mountTiles } from "../tiles.js";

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
  const lineParts = [];
  const last = rows[rows.length - 1];
  if (d.status === "running" && rows.length > 1 && last) {
    const a = rows[Math.max(0, rows.length - 6)];
    if (last.launch === a.launch && last.sec > a.sec) {
      const spg = (last.sec - a.sec) / (last.step - a.step);
      lineParts.push(`${fmtNum(spg, 1)} s/generation`);
      if (d.end) lineParts.push(`about ${fmtNum(((d.end - d.step) * spg) / 60, 1)} min left`);
    }
  }
  if (d.time) lineParts.push(`updated ${ago(d.time)}`);
  if (args.benchmark) lineParts.push(`benchmark ${args.benchmark}`);
  lineParts.push("evolution search (read only)");
  $("#runLine").textContent = lineParts.join(" · ");

  mountTiles($("#runTiles"), summaryTiles(d, rows, bench));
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

// ----- Summary tiles (ADR 0008, section 3) -----
// Each tile reads only the detail, generation rows, and bench rows this update already received.
// Bench rows carry food_top, val_forager, and (growing brains) conns_top_mean and hidden_top_mean on
// single-benchmark runs, or val_<benchmark>_food_top on mixed runs; a field no row carries leaves its
// tile at the en dash. The server sends the random reference (detail.random_food, parsed from es.log)
// and the social ablation (detail.ablation, from ablate-social.json); both stay null when unavailable.
const tileFinite = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
function tilePick(row, keys) {
  for (const k of keys) {
    const v = row ? tileFinite(row[k]) : null;
    if (v !== null) return v;
  }
  return null;
}
const fmtSigned = (v) => {
  const magnitude = Number(v).toLocaleString(undefined, {
    minimumFractionDigits: 1, maximumFractionDigits: 1,
  });
  return `${v > 0 ? "+" : ""}${magnitude.replace("-", "−")}`;
};
const tileSigned = fmtSigned;
const fmtCompact = (v) => {
  const n = tileFinite(v);
  if (n === null) return "–";
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return fmtNum(n);
};
function tileDrop(row, foodKey, directKeys, ablatedKeys) {
  const direct = tilePick(row, directKeys);
  if (direct !== null) return direct;
  const full = tilePick(row, [foodKey]);
  const ablated = tilePick(row, ablatedKeys);
  return full !== null && ablated !== null ? full - ablated : null;
}
function esFoodKey(list) {
  if (list.some((r) => tileFinite(r.food_top) !== null)) return "food_top";
  const dyn = new Set();
  for (const r of list) for (const k of Object.keys(r)) {
    if (/^val_.+_food_top$/.test(k) && tileFinite(r[k]) !== null) dyn.add(k);
  }
  return [...dyn].sort()[0] || null;
}
function esPace(d, rows) {
  const last = rows[rows.length - 1];
  if (!last || rows.length < 2) return "";
  const a = rows[Math.max(0, rows.length - 6)];
  if (a.launch !== last.launch || !(last.sec > a.sec) || !(last.step > a.step)) return "";
  const spg = (last.sec - a.sec) / (last.step - a.step);
  let s = `${fmtNum(spg, 1)} s/gen`;
  if (d.status === "running" && d.end && d.end > d.step) s += ` · ${fmtNum(((d.end - d.step) * spg) / 60, 1)} min left`;
  return s;
}
export function summaryTiles(d, rows, bench) {
  const source = bench.length ? bench : rows;
  const foodKey = esFoodKey(source);
  const valRows = foodKey ? source.filter((r) => tileFinite(r[foodKey]) !== null) : [];
  const benchName = foodKey && foodKey.startsWith("val_") ? foodKey.slice(4, -"_food_top".length) : null;
  const refs = (row) => {
    const out = [];
    const rand = tilePick(row, ["food_random", "val_random", "random_food"]) ?? tileFinite(d.random_food);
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
  const bestParts = best ? [`gen ${fmtNum(best.step)}`, benchName, ...refs(best)].filter(Boolean) : [];
  const lastParts = [];
  if (lastVal) {
    const change = prevVal ? `${tileSigned(lastVal[foodKey] - prevVal[foodKey])} food vs previous check` : null;
    lastParts.push(change || `gen ${fmtNum(lastVal.step)}`);
  }
  const fitRows = rows.slice(-50);
  const fitSpark = fitRows.map((r) => tileFinite(r.fitness_max));
  const fitLast = fitRows.length ? tileFinite(fitRows[fitRows.length - 1].fitness_max) : null;
  const sizeRows = source.filter((r) => tilePick(r, ["conns_top_mean", "hidden_top_mean"]) !== null);
  const sizeLast = sizeRows[sizeRows.length - 1] || null;
  const sizeFirst = sizeRows[0] || null;
  const sizeConns = sizeLast ? tilePick(sizeLast, ["conns_top_mean"]) : null;
  const sizeHidden = sizeLast ? tilePick(sizeLast, ["hidden_top_mean"]) : null;
  const sizeContextParts = [];
  if (sizeHidden !== null) sizeContextParts.push(`${fmtNum(sizeHidden, 1)} hidden`);
  if (sizeRows.length > 1 && sizeConns !== null) {
    const c0 = tilePick(sizeFirst, ["conns_top_mean"]);
    if (c0 !== null) sizeContextParts.push(`${fmtSigned(sizeConns - c0)} synapses vs gen ${fmtNum(sizeFirst.step)}`);
  }
  const sizeContext = sizeContextParts.length
    ? sizeContextParts.join(" · ")
    : sizeLast ? `top genomes at gen ${fmtNum(sizeLast.step)}` : "no network sizes yet";
  // The social effect comes from the ablation file the server sends as detail.ablation. The row sweep
  // only serves a detail from a server that does not send the field at all (undefined, not null).
  let social = null;
  const ablation = d.ablation && typeof d.ablation === "object" ? d.ablation : null;
  const ablZero = ablation ? tileFinite(ablation.msg_zero_drop) : null;
  const ablShuffled = ablation ? tileFinite(ablation.msg_shuffled_drop) : null;
  if (ablation && (ablZero !== null || ablShuffled !== null)) {
    social = {
      zero: ablZero,
      shuffled: ablShuffled,
      gen: tileFinite(ablation.coop_best_gen),
      seeds: tileFinite(ablation.seeds) ?? tileFinite(ablation.n),
    };
  } else if (d.ablation === undefined) {
    for (let i = rows.length - 1; i >= 0 && !social; i--) {
      const zero = tileDrop(
        rows[i], foodKey, ["msg_zero_drop"], ["food_msg_zero", "msg_zero_food", "food_top_msg_zero"],
      );
      const shuffled = tileDrop(
        rows[i], foodKey, ["msg_shuffled_drop"], ["food_msg_shuffled", "msg_shuffled_food", "food_top_msg_shuffled"],
      );
      if (zero !== null || shuffled !== null) social = { zero, shuffled, gen: null, seeds: null };
    }
  }
  const socialParts = [];
  if (social) {
    if (social.zero !== null) socialParts.push(`${fmtSigned(-social.zero)} zero`);
    if (social.shuffled !== null) socialParts.push(`${fmtSigned(-social.shuffled)} shuffled`);
  }
  const socialContext = social && social.gen !== null && social.gen !== undefined
    ? `ablation of gen ${fmtNum(social.gen)} genomes`
      + `${social.seeds !== null && social.seeds !== undefined ? `, ${fmtNum(social.seeds)} seeds` : ""}`
    : "food drop vs full validation";
  const socialTile = social && socialParts.length
    ? {
        label: "Social effect",
        value: socialParts.join(" · "),
        unit: "food",
        context: socialContext,
      }
    : { label: "Social effect", value: "–", empty: true, context: "ablation not loaded" };
  return [
    {
      label: "Generation",
      value: d.end ? `${fmtCompact(step)} / ${fmtCompact(d.end)}` : fmtCompact(step),
      context: esPace(d, rows),
      progress: d.end ? Math.min(1, step / d.end) : null,
    },
    {
      label: "Best validation",
      value: best ? fmtNum(best[foodKey], 1) : "–",
      unit: best ? "food" : undefined,
      empty: !best,
      context: best ? bestParts.join(" · ") : "no validation yet",
    },
    {
      label: "Last validation",
      value: lastVal ? fmtNum(lastVal[foodKey], 1) : "–",
      unit: lastVal ? "food" : undefined,
      empty: !lastVal,
      context: lastVal ? lastParts.join(" · ") : "no validation yet",
    },
    {
      label: "Training fitness",
      value: fitLast !== null ? fmtNum(fitLast, 1) : "–",
      empty: fitLast === null,
      context: fitLast !== null ? `last ${fitRows.length} generations` : "no fitness recorded yet",
      spark: fitSpark.some((v) => v !== null) ? fitSpark : [],
    },
    {
      label: "Network",
      value: sizeConns !== null ? fmtNum(sizeConns, 1) : "–",
      unit: sizeConns !== null ? "synapses" : undefined,
      empty: sizeConns === null,
      context: sizeContext,
    },
    socialTile,
  ];
}
