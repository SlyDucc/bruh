// The replay map: a canvas with the food grid (one hue, alpha by amount), agent trails and
// bodies, the scout ring, predator triangles, the selected agent's vision square and hearing
// circle, and the current step's calls (expanding rings plus sender-to-hearer lines).
import { cssVar, seriesColor } from "../dom.js";

export function hexRgb(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || "").trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rgba(cssColor, alpha) {
  const rgb = hexRgb(cssColor);
  if (!rgb) return cssColor;
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${Math.max(0, Math.min(1, alpha))})`;
}

// Loudness of one agent's sent vector at a step: the largest channel magnitude.
// Heard-lines below this strength are noise, not calls.
export const HEARD_LINE_MIN_STRENGTH = 0.1;

export function loudness(vec) {
  if (!vec) return 0;
  let m = 0;
  for (const v of vec) m = Math.max(m, Math.abs(Number(v) || 0));
  return m;
}

export function foodScale(replay, t) {
  const food = replay.arrays.food;
  if (!food || !food[t]) return null;
  let max = replay.foodMax || replay._foodMaxCache || 0;
  if (!max) {
    for (const row of food) for (const v of row) if (v > max) max = v;
    replay._foodMaxCache = max;
  }
  return { row: food[t], max: max || 1 };
}

function wrapDelta(d, size) {
  if (!size) return d;
  let v = d;
  while (v > size / 2) v -= size;
  while (v < -size / 2) v += size;
  return v;
}


function drawTerrain(g) {
  const { ctx, replay, step, mapW, mapH, kx, ky, X, Y, dpr, W, H } = g;
  ctx.fillStyle = cssVar("--surface-subtle") || cssVar("--s0");
  ctx.fillRect(0, 0, W, H);

  // Final terrain when the recording carries it: water cells are hatched in the
  // terrain-water token (never a series colour), poison cells carry a small
  // status-critical X, and food-patch centres are --text rings.
  const cellAt = (rows) => {
    if (!rows || !rows[step]) return null;
    const row = rows[step];
    if (Array.isArray(row[0])) {
      return (x, y) => row[x] && row[x][y] ? row[x][y] : 0;
    }
    return (x, y) => row[x * mapH + y] || 0;
  };
  const waterAt = cellAt(replay.arrays.water);
  const poisonAt = cellAt(replay.arrays.poison);
  if (waterAt || poisonAt) {
    const water = cssVar("--terrain-water");
    const hatchCanvas = document.createElement("canvas");
    hatchCanvas.width = 8;
    hatchCanvas.height = 8;
    const hg = hatchCanvas.getContext("2d");
    if (hg && water) {
      hg.strokeStyle = water;
      hg.lineWidth = 2;
      hg.beginPath();
      hg.moveTo(-2, 10);
      hg.lineTo(10, -2);
      hg.stroke();
    }
    const hatch = hg ? ctx.createPattern(hatchCanvas, "repeat") : null;
    for (let x = 0; x < mapW; x++) {
      for (let y = 0; y < mapH; y++) {
        if (waterAt && waterAt(x, y)) {
          ctx.fillStyle = rgba(water, 0.45);
          ctx.fillRect(X(x), Y(y), kx + 0.5, ky + 0.5);
          if (hatch) {
            ctx.fillStyle = hatch;
            ctx.fillRect(X(x), Y(y), kx + 0.5, ky + 0.5);
          }
        } else if (poisonAt && poisonAt(x, y) > 0) {
          const crit = cssVar("--status-critical");
          const inset = Math.min(kx, ky) * 0.22;
          ctx.strokeStyle = crit;
          ctx.lineWidth = Math.max(1, dpr);
          ctx.beginPath();
          ctx.moveTo(X(x) + inset, Y(y) + inset);
          ctx.lineTo(X(x) + kx - inset, Y(y) + ky - inset);
          ctx.moveTo(X(x) + kx - inset, Y(y) + inset);
          ctx.lineTo(X(x) + inset, Y(y) + ky - inset);
          ctx.stroke();
        }
      }
    }
  }
}

function drawFood(g) {
  const { ctx, replay, step, mapW, mapH, kx, ky, X, Y } = g;
  const scale = foodScale(replay, step);
  if (scale) {
    // Sequential neutral-to-green ramp (--food-1..5), bucketed by value against the episode max.
    const ramp = [1, 2, 3, 4, 5].map((i) => cssVar(`--food-${i}`));
    const { row, max } = scale;
    for (let x = 0; x < mapW; x++) {
      for (let y = 0; y < mapH; y++) {
        const v = row[x * mapH + y] || 0;
        if (v <= 0) continue;
        const bucket = Math.max(1, Math.min(5, Math.ceil((5 * v) / max)));
        ctx.fillStyle = ramp[bucket - 1];
        ctx.fillRect(X(x), Y(y), kx + 0.5, ky + 0.5);
      }
    }
  }
}

function drawTrails(g) {
  const { ctx, replay, step, dpr, X, Y, pos, isAlive } = g;
  // Trails: the last 20 positions of each living agent, fading toward the past.
  for (let a = 0; a < replay.agents; a++) {
    if (!isAlive(a) || !pos[a]) continue;
    ctx.strokeStyle = rgba(seriesColor(a), 0.85);
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    let pen = false;
    for (let t = Math.max(0, step - 19); t <= step; t++) {
      const p = replay.arrays.positions[t] && replay.arrays.positions[t][a];
      const on = !replay.arrays.alive[t] || replay.arrays.alive[t][a] !== false;
      if (!p || !on) {
        pen = false;
        continue;
      }
      const fade = 0.12 + (0.5 * (t - Math.max(0, step - 19))) / 20;
      ctx.strokeStyle = rgba(seriesColor(a), fade);
      ctx.beginPath();
      if (pen) ctx.moveTo(pen.x, pen.y);
      else ctx.moveTo(X(p[0]), Y(p[1]));
      ctx.lineTo(X(p[0]), Y(p[1]));
      ctx.stroke();
      pen = { x: X(p[0]), y: Y(p[1]) };
    }
  }
}

function drawSelectionRanges(g) {
  const { ctx, replay, step, selected, kx, ky, cell, X, Y, dpr, W, H, pos, isAlive } = g;
  // Selected agent ranges (under the bodies, over the food).
  const selP = pos[selected];
  if (selP && isAlive(selected)) {
    const vision = selected === replay.scout && replay.scoutVisionRange
      ? replay.scoutVisionRange
      : replay.visionRange;
    if (vision) {
      const gx = Math.floor(selP[0]) - vision;
      const gy = Math.floor(selP[1]) - vision;
      ctx.strokeStyle = cssVar("--muted");
      ctx.lineWidth = Math.max(1, dpr);
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.strokeRect(X(gx), Y(gy), (2 * vision + 1) * kx, (2 * vision + 1) * ky);
      ctx.setLineDash([]);
    }
    if (replay.hearRange) {
      // Hearing circle, clipped to the map rectangle and dashed so it reads as a range, not terrain.
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, W, H);
      ctx.clip();
      ctx.strokeStyle = cssVar("--line-strong");
      ctx.lineWidth = Math.max(1, dpr);
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.beginPath();
      ctx.arc(X(selP[0]), Y(selP[1]), replay.hearRange * cell, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }
  }
}

function drawCalls(g) {
  const { ctx, replay, step, mapW, mapH, kx, ky, cell, X, Y, dpr, pos, isAlive } = g;
  // Calls at this step: a ring at the hearing range, opacity by loudness; lines go to hearers.
  const sent = replay.arrays.sent;
  const heard = replay.arrays.heard;
  for (let a = 0; a < replay.agents; a++) {
    if (!pos[a] || !isAlive(a)) continue;
    const loud = sent ? loudness(sent[step] && sent[step][a]) : 0;
    if (loud <= 0) continue;
    const hearR = replay.hearRange || Math.max(mapW, mapH) / 2;
    // Ring opacity is proportional to how loud the call is; its radius is the hearing range.
    const alpha = Math.max(0, Math.min(1, loud));
    ctx.strokeStyle = rgba(seriesColor(a), alpha);
    ctx.lineWidth = Math.max(1.5, dpr * 1.5);
    ctx.beginPath();
    ctx.arc(X(pos[a][0]), Y(pos[a][1]), hearR * cell, 0, 2 * Math.PI);
    ctx.stroke();
    for (let b = 0; b < replay.agents; b++) {
      if (b === a || !pos[b] || !isAlive(b)) continue;
      const hv = heard ? loudness(heard[step] && heard[step][b]) : 0;
      const dx = wrapDelta(pos[b][0] - pos[a][0], mapW);
      const dy = wrapDelta(pos[b][1] - pos[a][1], mapH);
      const dist = Math.hypot(dx, dy);
      let strength = hv;
      if (!heard && replay.hearRange) strength = dist >= replay.hearRange ? 0 : (1 - dist / replay.hearRange) * loud;
      if (!heard && !replay.hearRange) strength = 0;
      if (strength < HEARD_LINE_MIN_STRENGTH) continue;
      ctx.strokeStyle = rgba(seriesColor(a), 0.2 + 0.6 * Math.min(1, strength));
      ctx.lineWidth = Math.max(1, dpr);
      ctx.beginPath();
      ctx.moveTo(X(pos[a][0]), Y(pos[a][1]));
      ctx.lineTo(X(pos[a][0] + dx), Y(pos[a][1] + dy));
      ctx.stroke();
    }
  }
}

function drawPatchCentres(g) {
  const { ctx, replay, kx, ky, X, Y, dpr } = g;
  // Food-patch centres: --text rings (the ring carries the meaning, not a colour).
  const centres = (replay.meta && replay.meta.patch_centers) || [];
  if (Array.isArray(centres) && centres.length) {
    ctx.strokeStyle = cssVar("--text");
    ctx.lineWidth = Math.max(1.5, dpr * 1.5);
    for (const c of centres) {
      if (!Array.isArray(c) || c.length < 2) continue;
      ctx.beginPath();
      ctx.arc(X(c[0] + 0.5), Y(c[1] + 0.5), Math.max(kx, ky) * 0.42, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
}

function drawPredators(g) {
  const { ctx, replay, step, kx, ky, cell, X, Y, dpr } = g;
  // Predators: --text outline triangles (stroke only, no fill), so the shape carries
  // the meaning and the critical status colour keeps its status-only meaning.
  const preds = (replay.arrays.predators[step] || []).filter((p) => p && p.length >= 2);
  ctx.strokeStyle = cssVar("--text");
  ctx.lineWidth = Math.max(1.5, dpr * 1.5);
  const pr = Math.max(4 * dpr, cell * 0.42);
  for (const p of preds) {
    const x = X(p[0]);
    const y = Y(p[1]);
    ctx.beginPath();
    ctx.moveTo(x, y - pr);
    ctx.lineTo(x - pr * 0.85, y + pr * 0.7);
    ctx.lineTo(x + pr * 0.85, y + pr * 0.7);
    ctx.closePath();
    ctx.stroke();
  }
}

function drawAgents(g) {
  const { ctx, replay, selected, cell, X, Y, dpr, pos, isAlive } = g;
  // Agents: filled circles in per-agent (series slot) colors, scout ringed, direction tick last move.
  const ar = Math.max(3.5 * dpr, cell * 0.34);
  for (let a = 0; a < replay.agents; a++) {
    if (!pos[a] || !isAlive(a)) continue;
    const x = X(pos[a][0]);
    const y = Y(pos[a][1]);
    ctx.fillStyle = seriesColor(a);
    ctx.beginPath();
    ctx.arc(x, y, ar, 0, 2 * Math.PI);
    ctx.fill();
    if (a === replay.scout) {
      ctx.strokeStyle = cssVar("--text");
      ctx.lineWidth = Math.max(1.5, dpr * 1.5);
      ctx.beginPath();
      ctx.arc(x, y, ar + 2.5 * dpr, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (a === selected) {
      ctx.strokeStyle = cssVar("--accent");
      ctx.lineWidth = Math.max(2, dpr * 2);
      ctx.beginPath();
      ctx.arc(x, y, ar + 5 * dpr, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
}

function drawDirectionTicks(g) {
  const { ctx, replay, step, mapW, mapH, cell, X, Y, dpr, pos, isAlive } = g;
  const ar = Math.max(3.5 * dpr, cell * 0.34);
  for (let a = 0; a < replay.agents; a++) {
    if (!pos[a] || !isAlive(a)) continue;
    let dx = 0;
    let dy = 0;
    if (step > 0 && replay.arrays.positions[step - 1] && replay.arrays.positions[step - 1][a]) {
      const q = replay.arrays.positions[step - 1][a];
      dx = wrapDelta(pos[a][0] - q[0], mapW);
      dy = wrapDelta(pos[a][1] - q[1], mapH);
    }
    if (!dx && !dy) {
      const act = replay.arrays.lastAction[step] && replay.arrays.lastAction[step][a];
      if (act && act.length >= 2) {
        dx = Number(act[0]) || 0;
        dy = Number(act[1]) || 0;
      }
    }
    if (!dx && !dy) continue;
    const len = Math.hypot(dx, dy) || 1;
    const x = X(pos[a][0]);
    const y = Y(pos[a][1]);
    ctx.strokeStyle = cssVar("--text");
    ctx.lineWidth = Math.max(1.5, dpr * 1.5);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + (dx / len) * ar * 1.7, y + (dy / len) * ar * 1.7);
    ctx.stroke();
  }
}

export function drawMap(canvas, replay, step, stepFloat, selected, opts = {}) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !replay || !replay.steps) return;
  const W = canvas.width;
  const H = canvas.height;
  const dpr = Math.max(1, W / Math.max(1, canvas.clientWidth || W));
  const { mapW, mapH } = replay;
  const kx = W / mapW;
  const ky = H / mapH;
  const cell = Math.min(kx, ky);
  const X = (x) => x * kx;
  const Y = (y) => y * ky;
  const pos = replay.arrays.positions[step] || [];
  const aliveRow = replay.arrays.alive[step] || [];
  const isAlive = (a) => aliveRow[a] !== false;
  const g = { ctx, replay, step, selected, W, H, dpr, mapW, mapH, kx, ky, cell, X, Y, pos, aliveRow, isAlive };
  drawTerrain(g);
  drawFood(g);
  drawTrails(g);
  drawSelectionRanges(g);
  drawCalls(g);
  drawPatchCentres(g);
  drawPredators(g);
  drawAgents(g);
  drawDirectionTicks(g);
  if (opts.onDraw) opts.onDraw();
}

export function sizeCanvas(canvas, replay) {
  const w = canvas.clientWidth || 640;
  const ratio = replay && replay.mapH ? replay.mapH / replay.mapW : 1;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(1, Math.round(w * ratio * dpr));
}
