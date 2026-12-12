// Branch compare view (ADR 0008 section 6, step 7): the branch and its parent side by
// side, with food eaten and alive agents for both, computed client-side from the
// replay/branch arrays. Layout stays simple: a stats table plus two small map
// canvases (parent left, branch right), and Load parent / Load branch buttons that
// hand the chosen recording back to the host replay view.
//
// Payloads are {meta, arrays} recordings (raw backend JSON) or normalized replays
// ({meta, arrays: {foodEaten per-step, foodTotal cumulative, alive, positions, food}}).
// Stats at a step t:
//   food eaten total  sum over agents of the cumulative food eaten up to t
//                     (arrays.foodTotal if present, else the running sum of
//                     arrays.food_eaten / foodEaten per-step rows, else 0 counts)
//   alive count       agents with alive[t][a] true (energy[t][a] above 0 as fallback)
// The modified-rules label shows when the branch record has modified_rules true
// (or its meta does, or it carries rules/water edits).
//
// Host callbacks (all optional):
//   loadParent(payload)  reuse the replay view to show the parent recording
//   loadBranch(payload)  reuse the replay view to show the branch recording
// Without callbacks the buttons dispatch "enn:compare-load" on the container
// (detail {which: "parent" | "branch", payload}).
// All page text goes in with textContent; nothing here uses innerHTML.
import { cssVar, toast as defaultToast } from "../dom.js";
import { isModifiedRules, modifiedRulesLabel } from "./editor/edits2.js";

function arraysOf(payload) {
  if (!payload || typeof payload !== "object") return {};
  return payload.arrays || payload.data || {};
}

function metaOf(payload) {
  if (!payload || typeof payload !== "object") return {};
  return payload.meta || {};
}

function num(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
}

function rowsOf(arrays, names) {
  for (const name of names) {
    if (Array.isArray(arrays[name])) return arrays[name];
  }
  return null;
}

// Food eaten total (all agents, cumulative to step t) and alive count at step t.
export function statsAt(payload, t) {
  const arrays = arraysOf(payload);
  const step = Math.max(0, Math.floor(num(t)));
  const aliveRows = rowsOf(arrays, ["alive", "alive_flags", "is_alive"]);
  const energyRows = rowsOf(arrays, ["energy", "energies"]);
  let alive = 0;
  const aliveRow = aliveRows && aliveRows[step];
  const energyRow = energyRows && energyRows[step];
  const count = Math.max(aliveRow ? aliveRow.length : 0, energyRow ? energyRow.length : 0);
  for (let a = 0; a < count; a++) {
    if (aliveRow) { if (aliveRow[a]) alive++; }
    else if (energyRow) { if (num(energyRow[a]) > 0) alive++; }
  }
  const totals = rowsOf(arrays, ["foodTotal", "food_total", "food_eaten_total"]);
  if (totals && totals[step]) {
    return { step, foodEatenTotal: totals[step].reduce((s, v) => s + num(v), 0), alive };
  }
  const perStep = rowsOf(arrays, ["foodEaten", "food_eaten", "food_per_agent", "food_gained"]);
  let foodEatenTotal = 0;
  if (perStep) {
    // A cumulative series (never decreases per agent) is already a total; a per-step
    // series is summed. Detecting per agent matches normalize.js in the replay view.
    const agents = perStep[step] ? perStep[step].length : 0;
    for (let a = 0; a < agents; a++) {
      let prev = -Infinity;
      let cumulative = true;
      for (let u = 0; u <= step; u++) {
        const v = perStep[u] ? num(perStep[u][a]) : 0;
        if (v < prev - 1e-9) { cumulative = false; break; }
        prev = v;
      }
      if (cumulative) {
        foodEatenTotal += perStep[step] ? num(perStep[step][a]) : 0;
      } else {
        for (let u = 0; u <= step; u++) foodEatenTotal += perStep[u] ? num(perStep[u][a]) : 0;
      }
    }
  }
  return { step, foodEatenTotal, alive };
}

// Stats at the last step of a recording (the headline numbers for the table).
export function finalStats(payload) {
  const arrays = arraysOf(payload);
  const perStep = rowsOf(arrays, ["foodTotal", "food_eaten", "foodEaten", "alive", "energy", "positions"]);
  const steps = payload && Number.isFinite(payload.steps)
    ? Math.floor(payload.steps)
    : (perStep ? perStep.length : 0);
  if (!steps) return { step: 0, foodEatenTotal: 0, alive: 0, steps: 0 };
  return { ...statsAt(payload, steps - 1), steps };
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function hexRgb(color) {
  const m = /^#?([0-9a-f]{6})$/i.exec(String(color || "").trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgba(color, alpha) {
  const rgb = hexRgb(color);
  if (!rgb) return color;
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${Math.max(0, Math.min(1, alpha))})`;
}


function miniMapDims(meta, arrays, food, step) {
  let mapW = Math.floor(num((Array.isArray(meta.map) && meta.map[0]) || meta.map_size || meta.mapW || 0));
  let mapH = Math.floor(num((Array.isArray(meta.map) && meta.map[1]) || meta.map_size || meta.mapH || 0));
  if ((!mapW || !mapH) && food && food[step]) {
    const row = food[step];
    if (Array.isArray(row[0])) { mapW = row.length; mapH = row[0].length; }
    else { mapW = Math.round(Math.sqrt(row.length)); mapH = mapW; }
  }
  if (!mapW) { mapW = 32; mapH = 32; }
  return { mapW, mapH };
}

function drawMiniFood(ctx, food, step, mapW, mapH, kx, ky) {
  if (!food || !food[step]) return;
  const row = food[step];
  const flat = Array.isArray(row[0]);
  let max = 0;
  for (const v of flat ? row.flat() : row) max = Math.max(max, num(v));
  const scale = max || 1;
  for (let x = 0; x < mapW; x++) {
    for (let y = 0; y < mapH; y++) {
      const v = num(flat ? (row[x] && row[x][y]) : row[x * mapH + y]);
      if (v <= 0) continue;
      ctx.fillStyle = rgba(cssVar("--accent"), 0.12 + 0.88 * Math.min(1, v / scale));
      ctx.fillRect(x * kx, y * ky, kx + 0.5, ky + 0.5);
    }
  }
}

function drawMiniAgents(ctx, payload, meta, arrays, step, kx, ky) {
  const positions = rowsOf(arrays, ["positions", "position", "pos"]);
  const aliveRows = rowsOf(arrays, ["alive", "alive_flags", "is_alive"]);
  // The scout ring follows the recording's scout, never agent 0 by default.
  const scoutRaw = payload.scout_sample ?? meta.scout_agent ?? meta.scout ?? payload.scout ?? null;
  const scout = scoutRaw && typeof scoutRaw === "object"
    ? (scoutRaw.index ?? scoutRaw.agent ?? null)
    : scoutRaw;
  const posRow = positions && positions[step];
  const aliveRow = aliveRows && aliveRows[step];
  if (posRow) {
    posRow.forEach((p, a) => {
      if (!p || (aliveRow && !aliveRow[a])) return;
      ctx.fillStyle = cssVar(`--s${a % 8}`) || cssVar("--accent");
      ctx.beginPath();
      ctx.arc(num(p[0]) * kx, num(p[1]) * ky, Math.max(2, Math.min(kx, ky) * 0.4), 0, 2 * Math.PI);
      ctx.fill();
      if (scout !== null && scout !== undefined && a === Number(scout)) {
        ctx.strokeStyle = cssVar("--text");
        ctx.lineWidth = Math.max(1, kx / 14);
        ctx.beginPath();
        ctx.arc(num(p[0]) * kx, num(p[1]) * ky, Math.max(kx, ky) * 0.8, 0, 2 * Math.PI);
        ctx.stroke();
      }
    });
  }
}

function drawMiniPredators(ctx, arrays, step, kx, ky) {
  const predators = rowsOf(arrays, ["predators", "predator_positions", "predator_pos"]);
  const predRow = predators && predators[step];
  if (predRow) {
    // Predators are --text outline triangles, never the critical status colour.
    ctx.strokeStyle = cssVar("--text");
    ctx.lineWidth = Math.max(1, kx / 10);
    for (const p of predRow) {
      if (!Array.isArray(p)) continue;
      const cx = num(p[0]) * kx;
      const cy = num(p[1]) * ky;
      const s = Math.max(kx, ky) * 0.7;
      ctx.beginPath();
      ctx.moveTo(cx, cy - s);
      ctx.lineTo(cx + s, cy + s);
      ctx.lineTo(cx - s, cy + s);
      ctx.closePath();
      ctx.stroke();
    }
  }
}

export function drawMiniMap(canvas, payload, t) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !payload) return;
  const W = canvas.width;
  const H = canvas.height;
  const meta = metaOf(payload);
  const arrays = arraysOf(payload);
  const step = Math.max(0, Math.floor(num(t)));
  const food = rowsOf(arrays, ["food", "food_per_cell", "food_grid", "terrain_food"]);
  const { mapW, mapH } = miniMapDims(meta, arrays, food, step);
  ctx.fillStyle = cssVar("--surface-subtle") || cssVar("--bg");
  ctx.fillRect(0, 0, W, H);
  const kx = W / mapW;
  const ky = H / mapH;
  drawMiniFood(ctx, food, step, mapW, mapH, kx, ky);
  drawMiniAgents(ctx, payload, meta, arrays, step, kx, ky);
  drawMiniPredators(ctx, arrays, step, kx, ky);
}

function fmt(v) {
  return Number.isFinite(v) ? String(Math.round(v * 10) / 10) : "0";
}

function statRow(label, parentValue, branchValue) {
  const tr = el("tr", "branch-compare-row");
  tr.appendChild(el("th", "branch-compare-label", label));
  tr.appendChild(el("td", "branch-compare-value", parentValue));
  tr.appendChild(el("td", "branch-compare-value", branchValue));
  return tr;
}

function compareStatsFor(opts) {
  const parentStats = opts.step === undefined
    ? finalStats(opts.parent)
    : { ...statsAt(opts.parent, opts.step), steps: finalStats(opts.parent).steps };
  const branchStats = opts.step === undefined
    ? finalStats(opts.branch)
    : { ...statsAt(opts.branch, opts.step), steps: finalStats(opts.branch).steps };
  return { parentStats, branchStats };
}

function buildCompareTable(parentStats, branchStats) {
  const table = el("table", "branch-compare-table");
  const thead = el("thead");
  const headRow = el("tr");
  for (const title of ["", "Parent", "Branch"]) headRow.appendChild(el("th", "", title));
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = el("tbody");
  tbody.appendChild(statRow("food eaten (total)", fmt(parentStats.foodEatenTotal), fmt(branchStats.foodEatenTotal)));
  tbody.appendChild(statRow("alive agents", String(parentStats.alive), String(branchStats.alive)));
  tbody.appendChild(statRow(
    "at step",
    String(parentStats.steps ? parentStats.step : 0),
    String(branchStats.steps ? branchStats.step : 0),
  ));
  table.appendChild(tbody);
  return table;
}

function buildCompareCanvases() {
  const canvases = el("div", "branch-compare-canvases");
  const parentBox = el("figure", "branch-compare-box");
  parentBox.appendChild(el("figcaption", "muted", "Parent"));
  const parentCanvas = document.createElement("canvas");
  parentCanvas.className = "branch-compare-canvas branch-compare-parent";
  parentCanvas.width = 256;
  parentCanvas.height = 256;
  parentBox.appendChild(parentCanvas);
  const branchBox = el("figure", "branch-compare-box");
  branchBox.appendChild(el("figcaption", "muted", "Branch"));
  const branchCanvas = document.createElement("canvas");
  branchCanvas.className = "branch-compare-canvas branch-compare-branch";
  branchCanvas.width = 256;
  branchCanvas.height = 256;
  branchBox.appendChild(branchCanvas);
  canvases.append(parentBox, branchBox);
  return { canvases, parentCanvas, branchCanvas };
}

function buildCompareActions(container, opts, announce) {
  const actions = el("div", "row branch-compare-actions");
  const loadParentBtn = el("button", "", "Load parent in replay view");
  loadParentBtn.type = "button";
  loadParentBtn.onclick = () => {
    if (opts.loadParent) opts.loadParent(opts.parent);
    else {
      container.dispatchEvent(new CustomEvent("enn:compare-load",
        { detail: { which: "parent", payload: opts.parent }, bubbles: true }));
    }
    announce("Loaded parent in the replay view");
  };
  const loadBranchBtn = el("button", "primary", "Load branch in replay view");
  loadBranchBtn.type = "button";
  loadBranchBtn.onclick = () => {
    if (opts.loadBranch) opts.loadBranch(opts.branch);
    else {
      container.dispatchEvent(new CustomEvent("enn:compare-load",
        { detail: { which: "branch", payload: opts.branch }, bubbles: true }));
    }
    announce("Loaded branch in the replay view");
  };
  actions.append(loadParentBtn, loadBranchBtn);
  return actions;
}

export function openBranchCompare(container, opts = {}) {
  const announce = (msg, err) => {
    if (opts.announce) opts.announce(msg, err);
    else defaultToast(msg, err);
  };
  container.replaceChildren();
  const root = el("div", "branch-compare card");
  const head = el("div", "row branch-compare-head");
  head.appendChild(el("h3", "grow", "Branch compare"));
  const record = opts.branchRecord || opts.branch || null;
  if (isModifiedRules(record)) {
    head.appendChild(el("span", "badge badge-modified", modifiedRulesLabel(record)));
  }
  root.appendChild(head);
  const { parentStats, branchStats } = compareStatsFor(opts);
  root.appendChild(buildCompareTable(parentStats, branchStats));
  const note = el("div", "muted branch-compare-note",
    isModifiedRules(record)
      ? "This branch runs modified rules, so parent and branch are not the same arena."
      : "Food eaten and alive counts are computed in the page from the recording arrays.");
  root.appendChild(note);
  const { canvases, parentCanvas, branchCanvas } = buildCompareCanvases();
  root.appendChild(canvases);
  root.appendChild(buildCompareActions(container, opts, announce));
  container.appendChild(root);
  drawMiniMap(parentCanvas, opts.parent, parentStats.step);
  drawMiniMap(branchCanvas, opts.branch, branchStats.step);
  return {
    root,
    parentCanvas,
    branchCanvas,
    parentStats,
    branchStats,
    redraw(step) {
      drawMiniMap(parentCanvas, opts.parent, step === undefined ? parentStats.step : step);
      drawMiniMap(branchCanvas, opts.branch, step === undefined ? branchStats.step : step);
    },
  };
}
