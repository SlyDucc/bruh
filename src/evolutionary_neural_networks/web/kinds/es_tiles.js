// Summary tiles for evolution search runs: the generation, validation, fitness,
// network-size, seed-racing, and social-effect tiles derived from one update's rows.
// Each tile reads only the detail, generation rows, and bench rows the update already
// received; a field no row carries leaves its tile at the en dash.
import { fmtNum } from "../dom.js";

// ----- Summary tiles (ADR 0008, section 3) -----
// Bench rows carry food_top, val_forager, and (growing brains) conns_top_mean and hidden_top_mean on
// single-benchmark runs, or val_<benchmark>_food_top on mixed runs. The server sends the random
// reference (detail.random_food, parsed from es.log) and the social ablation (detail.ablation,
// from ablate-social.json); both stay null when unavailable.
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

function esValidation(d, rows, bench) {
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
  const bestParts = best ? [`gen ${fmtNum(best.step)}`, benchName, ...refs(best)].filter(Boolean) : [];
  const lastParts = [];
  if (lastVal) {
    const change = prevVal ? `${tileSigned(lastVal[foodKey] - prevVal[foodKey])} food vs previous check` : null;
    lastParts.push(change || `gen ${fmtNum(lastVal.step)}`);
  }
  return { source, foodKey, best, lastVal, bestParts, lastParts };
}

function networkSummary(source) {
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
  return { sizeConns, sizeContext };
}

function socialData(d, rows, foodKey) {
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
  return social;
}

function socialTile(social) {
  const socialParts = [];
  if (social) {
    if (social.zero !== null) socialParts.push(`${fmtSigned(-social.zero)} zero`);
    if (social.shuffled !== null) socialParts.push(`${fmtSigned(-social.shuffled)} shuffled`);
  }
  const socialContext = social && social.gen !== null && social.gen !== undefined
    ? `ablation of gen ${fmtNum(social.gen)} genomes`
      + `${social.seeds !== null && social.seeds !== undefined ? `, ${fmtNum(social.seeds)} seeds` : ""}`
    : "food drop vs full validation";
  return social && socialParts.length
    ? {
        label: "Social effect",
        value: socialParts.join(" · "),
        unit: "food",
        context: socialContext,
      }
    : { label: "Social effect", value: "–", empty: true, context: "ablation not loaded" };
}

function raceTile(rows) {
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
  return raceLast ? {
      label: "Seed racing",
      value: raceS1 !== null && raceS2 !== null ? `${fmtNum(raceS1)} then ${fmtNum(raceS2)}` : "–",
      unit: raceS1 !== null && raceS2 !== null ? "seeds" : undefined,
      empty: raceS1 === null || raceS2 === null,
      context: raceParts.length ? raceParts.join(" · ") : "no stage means yet",
    } : null;
}

function fitnessTile(rows) {
  const fitRows = rows.slice(-50);
  const fitSpark = fitRows.map((r) => tileFinite(r.fitness_max));
  const fitLast = fitRows.length ? tileFinite(fitRows[fitRows.length - 1].fitness_max) : null;
  return {
    label: "Training fitness",
    value: fitLast !== null ? fmtNum(fitLast, 1) : "–",
    empty: fitLast === null,
    context: fitLast !== null ? `last ${fitRows.length} generations` : "no fitness recorded yet",
    spark: fitSpark.some((v) => v !== null) ? fitSpark : [],
  };
}

export function summaryTiles(d, rows, bench) {
  const v = esValidation(d, rows, bench);
  const step = tileFinite(d.step) ?? 0;
  const net = networkSummary(v.source);
  const race = raceTile(rows);
  return [
    {
      label: "Generation",
      value: d.end ? `${fmtCompact(step)} / ${fmtCompact(d.end)}` : fmtCompact(step),
      context: esPace(d, rows),
      progress: d.end ? Math.min(1, step / d.end) : null,
    },
    {
      label: "Best validation",
      value: v.best ? fmtNum(v.best[v.foodKey], 1) : "–",
      unit: v.best ? "food" : undefined,
      empty: !v.best,
      context: v.best ? v.bestParts.join(" · ") : "no validation yet",
    },
    {
      label: "Last validation",
      value: v.lastVal ? fmtNum(v.lastVal[v.foodKey], 1) : "–",
      unit: v.lastVal ? "food" : undefined,
      empty: !v.lastVal,
      context: v.lastVal ? v.lastParts.join(" · ") : "no validation yet",
    },
    fitnessTile(rows),
    ...(race ? [race] : []),
    {
      label: "Network",
      value: net.sizeConns !== null ? fmtNum(net.sizeConns, 1) : "–",
      unit: net.sizeConns !== null ? "synapses" : undefined,
      empty: net.sizeConns === null,
      context: net.sizeContext,
    },
    socialTile(socialData(d, rows, v.foodKey)),
  ];
}
