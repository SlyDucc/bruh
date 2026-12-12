// Terrain preview for the world editor: paints pending poison/water/land brush strokes,
// patch rings, and predator triangles on the overlay canvas in their final look.
import { cssVar } from "../../dom.js";
import { rgba } from "../map.js";
import { patchCenters, predatorPositions } from "./edits2.js";
import { brushCells, setHint } from "./tools2_pointer.js";

let hatchCache = { color: null, canvas: null };
function hatchPattern(ctx, color) {
  if (hatchCache.color !== color || !hatchCache.canvas) {
    const c = document.createElement("canvas");
    c.width = 8;
    c.height = 8;
    const g = c.getContext("2d");
    if (!g) return color;
    g.strokeStyle = color;
    g.lineWidth = 2;
    g.beginPath();
    g.moveTo(-2, 10);
    g.lineTo(10, -2);
    g.stroke();
    hatchCache = { color, canvas: c };
  }
  return ctx.createPattern(hatchCache.canvas, "repeat") || color;
}

function dashedCells(ctx, cells, color, kx, ky, dash) {
  ctx.save();
  ctx.strokeStyle = rgba(color, 0.95);
  ctx.lineWidth = Math.max(1, kx / 12);
  ctx.setLineDash([dash, dash * 0.7]);
  for (const [x, y] of cells) ctx.strokeRect(x * kx, y * ky, kx, ky);
  ctx.restore();
}

function tintCells(ctx, cells, color, alpha, kx, ky) {
  ctx.fillStyle = rgba(color, alpha);
  for (const [x, y] of cells) ctx.fillRect(x * kx, y * ky, kx + 1, ky + 1);
}

function paintBrush(ctx, cells, kind, kx, ky, waterColor, dash) {
  if (!cells.length) return;
  if (kind === "water") {
    tintCells(ctx, cells, waterColor, 0.45, kx, ky);
    ctx.save();
    ctx.fillStyle = hatchPattern(ctx, waterColor);
    for (const [x, y] of cells) ctx.fillRect(x * kx, y * ky, kx + 1, ky + 1);
    ctx.restore();
    dashedCells(ctx, cells, waterColor, kx, ky, dash);
  } else if (kind === "poison") {
    const crit = cssVar("--status-critical");
    tintCells(ctx, cells, crit, 0.18, kx, ky);
    dashedCells(ctx, cells, crit, kx, ky, dash);
    ctx.save();
    ctx.strokeStyle = crit;
    ctx.lineWidth = Math.max(1.5, kx / 8);
    const inset = Math.min(kx, ky) * 0.22;
    for (const [x, y] of cells) {
      const x0 = x * kx + inset;
      const x1 = (x + 1) * kx - inset;
      const y0 = y * ky + inset;
      const y1 = (y + 1) * ky - inset;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.moveTo(x1, y0);
      ctx.lineTo(x0, y1);
      ctx.stroke();
    }
    ctx.restore();
  } else if (kind === "land") {
    tintCells(ctx, cells, cssVar("--line-strong"), 0.5, kx, ky);
    dashedCells(ctx, cells, cssVar("--line-strong"), kx, ky, dash);
  }
}

function ringAt(ctx, cell, kx, ky, textColor) {
  ctx.save();
  ctx.strokeStyle = textColor;
  ctx.lineWidth = Math.max(1.5, kx / 8);
  ctx.beginPath();
  ctx.arc((cell[0] + 0.5) * kx, (cell[1] + 0.5) * ky, Math.max(kx, ky) * 0.42, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.restore();
}

function triangleAt(ctx, cx, cy, size, kx, textColor) {
  ctx.save();
  ctx.strokeStyle = textColor;
  ctx.lineWidth = Math.max(1.5, kx / 8);
  ctx.beginPath();
  ctx.moveTo(cx, cy - size);
  ctx.lineTo(cx + size, cy + size);
  ctx.lineTo(cx - size, cy + size);
  ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

export function cellFromEvent(s, ev) {
  const { overlay } = s;
  const r = s.replay();
  if (!r || !r.mapW) return null;
  const rect = overlay.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const x = Math.floor(((ev.clientX - rect.left) / rect.width) * r.mapW);
  const y = Math.floor(((ev.clientY - rect.top) / rect.height) * r.mapH);
  if (x < 0 || y < 0 || x >= r.mapW || y >= r.mapH) return null;
  return [x, y];
}

export function syncOverlaySize(s) {
  const { overlay, canvas } = s;
  if (overlay.width !== canvas.width) overlay.width = canvas.width;
  if (overlay.height !== canvas.height) overlay.height = canvas.height;
}

export function drawPreview(s) {
  const { overlay, queue } = s;
  if (s.destroyed) return;
  syncOverlaySize(s);
  const ctx = overlay.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const r = s.replay();
  if (!r || !r.mapW || !overlay.width) return;
  const kx = overlay.width / r.mapW;
  const ky = overlay.height / r.mapH;
  const textColor = cssVar("--text");
  const waterColor = cssVar("--terrain-water") || cssVar("--s5");
  const dash = Math.max(3, kx / 4);
  for (const edit of queue.edits) {
    if (edit.step !== s.stepNow()) continue;
    if (edit.cells) {
      paintBrush(ctx, edit.cells, edit.kind, kx, ky, waterColor, dash);
    } else if (edit.cell && edit.kind.startsWith("patch")) {
      ringAt(ctx, edit.cell, kx, ky, textColor);
      if (edit.from) ringAt(ctx, edit.from, kx, ky, textColor);
    } else if (edit.cell && edit.kind.startsWith("predator")) {
      triangleAt(ctx, (edit.cell[0] + 0.5) * kx, (edit.cell[1] + 0.5) * ky, Math.max(kx, ky) * 0.7, kx, textColor);
    }
  }
  if (s.tool === "patch") {
    for (const c of patchCenters(r, s.stepNow())) ringAt(ctx, c, kx, ky, textColor);
  }
  if (s.tool === "predator") {
    for (const p of predatorPositions(r, s.stepNow())) triangleAt(ctx, p[0] * kx, p[1] * ky, Math.max(kx, ky) * 0.8, kx, textColor);
  }
  if (["poison", "water", "land"].includes(s.tool)) {
    const cells = s.stroke
      ? [...s.stroke.cells].map((s) => s.split(",").map(Number))
      : s.hoverCell ? brushCells(s.hoverCell[0], s.hoverCell[1], s.brushSize(), r.mapW, r.mapH) : [];
    paintBrush(ctx, cells, s.tool, kx, ky, waterColor, dash);
    if (s.tool === "land" && cells.length) {
      setHint(s, `Land brush: ${cells.length} cell${cells.length === 1 ? "" : "s"} will become land.`);
    }
    if (s.tool === "water" && cells.length) {
      setHint(s, `Water brush: ${cells.length} cells will become water (food there is deleted).`);
    }
  } else if (s.tool === "patch" && s.hoverCell) {
    dashedCells(ctx, [s.hoverCell], textColor, kx, ky, dash);
  } else if (s.tool === "predator" && s.hoverCell) {
    triangleAt(ctx, (s.hoverCell[0] + 0.5) * kx, (s.hoverCell[1] + 0.5) * ky, Math.max(kx, ky) * 0.7, kx, textColor);
  }
  if (s.pendingPatch) ringAt(ctx, s.pendingPatch.centre, kx, ky, textColor);
  if (s.pendingPredator !== null && s.pendingPredator >= 0) {
    const p = predatorPositions(r, s.stepNow())[s.pendingPredator];
    if (p) {
      ctx.strokeStyle = textColor;
      ctx.lineWidth = Math.max(1.5, kx / 6);
      ctx.beginPath();
      ctx.arc(p[0] * kx, p[1] * ky, Math.max(kx, ky) * 0.9, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (s.hoverCell) dashedCells(ctx, [s.hoverCell], textColor, kx, ky, dash);
  }
}

