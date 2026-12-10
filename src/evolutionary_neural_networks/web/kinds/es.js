// The evolution search run kind: one row per generation, validation scores, and the arena viewer.
import { $, esc, fmtNum, ago, seriesColor, toast, cssVar } from "../dom.js";
import { api } from "../api.js";
import { state } from "../state.js";
import { openEsCloneForm, openEsContinueForm } from "../editor.js";
import { chartBox, setChartData, createChartLink } from "../charts.js";
import { bindViewerButtons } from "../viewer.js";
import { notesCard, bindNotes } from "../notes.js";
import { mountTiles } from "../tiles.js";
import { replaySection, bindReplay, syncReplayGenomes } from "../replay/replay.js";

export const viewerHint = "Choose a genome file, a genome (0 = best) and a benchmark seed, and click Watch arena to see the agents in an episode.";
export const compareNote = "Validation skill and food of the top genomes, by generation. Runs on different benchmarks are not comparable.";
export const compareTitles = ["Skill", "Food eaten"];
export const compareCharts = [["Best training fitness", "cmp-fit"]];

// A run of evolutionary_neural_networks.es: one log.jsonl row for each generation, with validation scores
// (skill_*, food_*) every bench_every generations. The dashboard only shows these runs.

let chartLink = createChartLink();

// GROW_SOCIAL tri-state from the run detail: true/false when the config carries the flag
// (d.config.config.GROW_SOCIAL or d.config.args.grow_social, at any depth), else undefined.
function coerceFlag(v) {
  if (typeof v === "boolean") return v;
  if (typeof v === "number") return v !== 0;
  if (typeof v === "string") {
    const s = v.trim().toLowerCase();
    if (["true", "1", "yes", "on"].includes(s)) return true;
    if (["false", "0", "no", "off", ""].includes(s)) return false;
  }
  return undefined;
}
export function growSocialFlag(d) {
  // config.json holds {args, source, config}; config.config is the merged
  // benchmark-plus-overrides world config, so its GROW_SOCIAL wins.
  const direct = [d?.config?.config?.GROW_SOCIAL, d?.config?.GROW_SOCIAL,
    d?.config?.args?.grow_social, d?.config?.args?.GROW_SOCIAL];
  const hit = direct.find((v) => v !== undefined && v !== null);
  const coerced = coerceFlag(hit);
  if (coerced !== undefined) return coerced;
  let found;
  const walk = (v, depth) => {
    if (found !== undefined || depth > 6 || !v || typeof v !== "object") return;
    for (const [k, val] of Object.entries(v)) {
      if (k.toLowerCase().replace(/-/g, "_") === "grow_social") {
        found = coerceFlag(val) ?? Boolean(val);
        return;
      }
      walk(val, depth + 1);
      if (found !== undefined) return;
    }
  };
  walk(d?.config, 0);
  if (found === undefined) walk(d, 0);
  return found;
}
function finiteOrNull(v) {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}
const pts = (rows, key) => (rows || []).filter((r) => Number.isFinite(r[key])).map((r) => [r.step, r[key]]);
const pickKey = (rows, keys) => keys.find((k) => (rows || []).some((r) => Number.isFinite(r[k])));
const lastFinite = (rows, keys) => {
  const k = pickKey(rows, keys);
  if (!k) return null;
  const hit = [...rows].reverse().find((r) => Number.isFinite(r[k]));
  return hit ? hit[k] : null;
};
function oneSeries(rows, name, keys, color, extra = {}) {
  const k = pickKey(rows, keys);
  return k ? { name, color, points: pts(rows, k), markers: true, ...extra } : null;
}
const FORAGER_KEYS = ["val_forager", "forager_food", "bench_forager", "forager"];
const RANDOM_KEYS = ["val_random", "random_food", "bench_random", "val_random_food"];
const SOCIAL_CONN_KEYS = ["soc_conns_top_mean", "social_conns_top_mean", "conns_social_top_mean",
  "social_in_top_mean", "soc_in_top_mean", "soc_top_mean", "from_soc_top_mean"];
const MSG_STD_KEYS = ["msg_std", "msg_std_top_mean"];
const ABLATION_KEYS = [["msg_zero_drop", "msg zero drop"], ["msg_shuffled_drop", "msg shuffled drop"]];
function bandAligned(rows, loKey, hiKey) {
  if (!loKey || !hiKey) return null;
  const lo = new Map(pts(rows, loKey));
  const xs = pts(rows, hiKey).filter(([x]) => lo.has(x)).map(([x]) => x);
  if (xs.length <= 1) return null;
  const hi = new Map(pts(rows, hiKey));
  return { lower: xs.map((x) => [x, lo.get(x)]), upper: xs.map((x) => [x, hi.get(x)]) };
}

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
  acc["cmp-skill"].push({ name: n, color, markers: true,
    points: bench.map((r) => [r.step, r.skill_top ?? null]) });
  const forager = lastFinite(bench, FORAGER_KEYS);
  // `forager` marks the food series for the compare view's relative-to-forager y mode.
  acc["cmp-food"].push({ name: n, color, markers: true,
    points: bench.map((r) => [r.step, r.food_top ?? null]), ...(forager ? { forager } : {}) });
  acc["cmp-fit"].push({ name: n, color, points: rows.map((r) => [r.step, r.fitness_max ?? null]) });
  return i;
}
export function renderShell(d) {
  chartLink = createChartLink();
  $("#main").innerHTML = `
    <div class="card">
      <div class="row"><h3 class="grow run-title" style="margin:0">${esc(d.name)} <span class="badge" id="runBadge"></span></h3>
        <button id="esStartBtn">Start</button>
        <button class="danger" id="esStopBtn" hidden>Stop</button>
        <button id="esContinueBtn">Continue</button>
        <button id="esCloneBtn">Clone as new experiment</button></div>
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
    ${replaySection()}
    <div class="charts">
      ${chartBox("Validation food eaten", "e-food")}
      ${chartBox("Training fitness", "e-fit")}
      ${chartBox("Network size", "e-size")}
      ${chartBox("Signaling", "e-sig")}
    </div>
    ${notesCard()}
    <div class="card"><h3>Search output (es.log)</h3><pre id="log"></pre></div>
    <div class="card"><h3>Details</h3><div id="details"></div></div>`;
  bindNotes(d);
  const current = () => state.view.detail || d;
  $("#esStopBtn").onclick = async () => {
    if (!confirm(`Stop ${d.name}?`)) return;
    try { await api(`/api/runs/${encodeURIComponent(d.name)}/stop`, {}); toast("Stopping\u2026"); } catch (e) { toast(e.message, true); }
  };
  $("#esContinueBtn").onclick = async () => { try { await openEsContinueForm(current()); } catch (e) { toast(e.message, true); } };
  $("#esCloneBtn").onclick = async () => { try { await openEsCloneForm(current()); } catch (e) { toast(e.message, true); } };
  bindViewerButtons(d, (snapshot) => ({ snapshot, rank: Number($("#arenaRank").value), seed: Number($("#arenaSeed").value) }), viewerHint);
  bindReplay(d);
}
export function update(d, rows, bench, log) {
  state.view.detail = d;
  syncReplayGenomes(d);
  const sel = $("#snapSel");
  if (sel.dataset.list !== d.genome_files.join("|")) {
    sel.dataset.list = d.genome_files.join("|");
    sel.innerHTML = d.genome_files.map((f) => `<option value="${esc(f)}">${esc(f.split("/").pop())}</option>`).join("");
    $("#showWorld").disabled = !d.genome_files.length;
    if (!d.genome_files.length) $("#worldLine").textContent = "This run has no genome file yet. The search writes genomes.npz while it runs.";
  }
  const badge = $("#runBadge");
  badge.textContent = d.status; badge.className = `badge ${d.status}`;
  $("#esStopBtn").hidden = d.status !== "running";
  $("#esContinueBtn").hidden = d.status === "running" || !(d.config && d.config.args);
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
  lineParts.push("evolution search");
  $("#runLine").textContent = lineParts.join(" · ");

  mountTiles($("#runTiles"), summaryTiles(d, rows, bench));
  const xOpts = { link: chartLink, xLabel: "generation" };
  const foodTop = oneSeries(bench, "top", ["food_top", "bench_food_top"], seriesColor(0));
  const foodBest = oneSeries(bench, "best", ["food_best", "bench_food_best"], seriesColor(1));
  const randomVal = lastFinite(bench, RANDOM_KEYS) ?? finiteOrNull(d?.random_food);
  const foragerVal = lastFinite(bench, FORAGER_KEYS);
  const refLines = [
    ...(randomVal !== null ? [{ value: randomVal, label: `random ${+randomVal.toPrecision(3)}` }] : []),
    ...(foragerVal !== null ? [{ value: foragerVal, label: `forager ${+foragerVal.toPrecision(3)}` }] : []),
  ];
  let bestGen = null;
  if (foodTop) for (const [x, y] of foodTop.points) if (!bestGen || y > bestGen.y) bestGen = { x, y };
  setChartData("e-food", {
    series: [foodTop, foodBest].filter(Boolean), refLines,
    verticalLines: bestGen ? [{ x: bestGen.x, label: `best gen ${bestGen.x}` }] : [],
  }, { ...xOpts, yLabel: "food eaten", yMin: 0 });
  const fitMax = oneSeries(rows, "max", ["fitness_max"], seriesColor(0), { markers: false });
  const fitElites = oneSeries(rows, "elites", ["fitness_elites"], cssVar("--muted") || seriesColor(1),
    { markers: false, width: 1 });
  const fitBand = bandAligned(rows, pickKey(rows, ["fitness_mean"]), pickKey(rows, ["fitness_max"]));
  if (fitMax && fitBand) fitMax.band = fitBand;
  setChartData("e-fit", { series: [fitMax, fitElites].filter(Boolean) }, { ...xOpts, yLabel: "fitness" });
  setChartData("e-size", {
    series: [
      oneSeries(bench, "synapses", ["conns_top_mean"], seriesColor(0)),
      oneSeries(bench, "hidden neurons", ["hidden_top_mean"], seriesColor(1)),
      oneSeries(bench, "social-input synapses", SOCIAL_CONN_KEYS, seriesColor(2)),
    ].filter(Boolean),
  }, { ...xOpts, yLabel: "count (top genomes)", yMin: 0 });
  // Signaling shows only for GROW_SOCIAL runs (ADR 0008, section 4). Its series
  // appear when bench rows carry the signaling keys (msg_std, ablation drops).
  const sigHas = (arr) => (arr || []).some((r) => MSG_STD_KEYS.some((k) => Number.isFinite(r[k])));
  const srcForSig = sigHas(bench) ? bench : rows;
  const showSig = growSocialFlag(d) === true;
  const sigHost = $("#e-sig");
  if (sigHost?.parentElement) sigHost.parentElement.hidden = !showSig;
  if (showSig) {
    // The ablation report (detail.ablation, from ablate-social.json) feeds the chart when
    // present: one msg_std point and one point per drop, at the best generation.
    const abl = d?.ablation && typeof d.ablation === "object" ? d.ablation : null;
    const ablNum = (keys) => {
      if (!abl) return null;
      for (const k of keys) {
        const n = finiteOrNull(abl[k]);
        if (n !== null) return n;
      }
      return null;
    };
    const ablGen = ablNum(["coop_best_gen", "best_gen", "generation", "gen"]) ?? bestGen?.x ?? null;
    const ablSeries = [];
    if (abl && ablGen !== null) {
      const msgStd = ablNum(MSG_STD_KEYS);
      if (msgStd !== null) {
        ablSeries.push({ name: "msg_std", color: seriesColor(0), markers: true,
          points: [[ablGen, msgStd]] });
      }
      ABLATION_KEYS.forEach(([k, label], i) => {
        const drop = ablNum([k]);
        if (drop !== null) {
          ablSeries.push({ name: label, color: seriesColor(1 + i), markers: true,
            points: [[ablGen, drop]] });
        }
      });
    }
    setChartData("e-sig", {
      series: ablSeries.length ? ablSeries : [
        oneSeries(srcForSig, "msg_std", MSG_STD_KEYS, seriesColor(0)),
        oneSeries(srcForSig, "social-input synapses", SOCIAL_CONN_KEYS, seriesColor(1)),
        ...ABLATION_KEYS.map(([k, label], i) => oneSeries(srcForSig, label, [k], seriesColor(2 + i))).filter(Boolean),
      ].filter(Boolean),
    }, { ...xOpts, yLabel: "signaling (bench rows)",
      emptyText: "No signaling data. Run experiments/ablate_social.py to add it." });
  }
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
  // Seed racing (stage 1 scores the whole population, stage 2 rescores the kept genomes):
  // shown only when a generation row carries the stage fields, so unraced runs keep the six tiles.
  const raceRows = rows.filter((r) => tileFinite(r.stage1_mean) !== null || tileFinite(r.stage2_seeds) !== null);
  const raceLast = raceRows[raceRows.length - 1] || null;
  const raceS1 = raceLast ? tilePick(raceLast, ["stage1_seeds"]) : null;
  const raceS2 = raceLast ? tilePick(raceLast, ["stage2_seeds"]) : null;
  const raceM1 = raceLast ? tilePick(raceLast, ["stage1_mean"]) : null;
  const raceM2 = raceLast ? tilePick(raceLast, ["stage2_mean"]) : null;
  const raceKept = raceLast ? tilePick(raceLast, ["race_kept"]) : null;
  const raceParts = [];
  if (raceM1 !== null) raceParts.push(`stage 1 mean ${fmtNum(raceM1, 1)}`);
  if (raceM2 !== null) raceParts.push(`stage 2 mean ${fmtNum(raceM2, 1)}`);
  if (raceKept !== null) raceParts.push(`${fmtNum(raceKept)} kept`);
  const raceTile = raceLast ? {
      label: "Seed racing",
      value: raceS1 !== null && raceS2 !== null ? `${fmtNum(raceS1)} then ${fmtNum(raceS2)}` : "–",
      unit: raceS1 !== null && raceS2 !== null ? "seeds" : undefined,
      empty: raceS1 === null || raceS2 === null,
      context: raceParts.length ? raceParts.join(" · ") : "no stage means yet",
    } : null;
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
    ...(raceTile ? [raceTile] : []),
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
