// Pure canvas rendering for the side and top views. Cell colors are built
// at one pixel per cell and scaled up nearest-neighbor, while the canvas
// backing store keeps SCALE pixels per cell so vector marks (the selection
// outline, agent facing ticks) stay sub-cell instead of filling a cell.
// Colors come from the server palette and from the --s0..--s7 design tokens.
import { burningAt, materialAt, overlaySnapshotT, topAt } from "./decode.js";
import { flameColor, overlayColor } from "./view3d/color.js";
import { BODY_RADIUS, HALF_SEGMENT, bodyCenter, gaze } from "./view3d/capsule.js";

export { overlayColor } from "./view3d/color.js";
export const FACING_LABELS = ["+x", "+z", "-x", "-z"];

function blend(base, tint) {
  const [r, g, b, alpha] = tint;
  return [
    Math.round(base[0] * (1 - alpha) + r * alpha),
    Math.round(base[1] * (1 - alpha) + g * alpha),
    Math.round(base[2] * (1 - alpha) + b * alpha),
  ];
}

function materialColor(info, matId, snap, x, y, z) {
  const colors = (info.palette && info.palette.colors) || [];
  const base = colors[matId] || [0, 0, 0];
  const index = (z * snap.shape[1] + y) * snap.shape[0] + x;
  return burningAt(snap.burning, index) ? flameColor(...base) : base;
}

function cssVar(opts, name) {
  if (opts.cssVar) return opts.cssVar(name);
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function slotColor(opts, slot) {
  return cssVar(opts, `--s${((slot % 8) + 8) % 8}`) || cssVar(opts, "--text");
}

const SCALE = 4;
const BACKING_PX = 1 / SCALE; // one backing-store pixel, in cell units
let scratch = null;

function fitCanvas(canvas, width, height) {
  const w = width * SCALE, h = height * SCALE;
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(SCALE, 0, 0, SCALE, 0, 0);
  ctx.imageSmoothingEnabled = false;
  return ctx;
}

function blitCells(ctx, img, width, height) {
  if (!scratch) scratch = document.createElement("canvas");
  scratch.width = width;
  scratch.height = height;
  scratch.getContext("2d").putImageData(img, 0, 0);
  ctx.drawImage(scratch, 0, 0, width, height);
}

function overlayTint(opts, snap, name, x, y, z) {
  if (!name || !snap.overlays[name]) return null;
  return overlayColor(name, overlaySnapshotT(snap.overlays[name], x, y, z));
}

// Selection outline: one backing pixel wide and inset by half that width,
// so the stroke stays inside the cell and the cell stays visible.
function frameCell(ctx, x, y, color) {
  const half = BACKING_PX / 2;
  ctx.strokeStyle = color;
  ctx.lineWidth = BACKING_PX;
  ctx.strokeRect(x + half, y + half, 1 - 2 * half, 1 - 2 * half);
}

function fillCircle(ctx, x, y, radius) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fill();
}

function drawSideBody(ctx, agent, z, sizeY, opts) {
  const [cx, cy, cz] = bodyCenter(agent);
  const distance = Math.max(0, Math.abs(cz - z - 0.5) - 0.5);
  const adjacent = distance >= BODY_RADIUS;
  const half = adjacent ? BODY_RADIUS : Math.sqrt(BODY_RADIUS ** 2 - distance ** 2);
  const y = sizeY - cy;
  const color = slotColor(opts, agent.slot);
  ctx.beginPath();
  ctx.arc(cx, y - HALF_SEGMENT, half, Math.PI, 2 * Math.PI);
  ctx.arc(cx, y + HALF_SEGMENT, half, 0, Math.PI);
  ctx.closePath();
  if (adjacent) {
    ctx.strokeStyle = color;
    ctx.lineWidth = BACKING_PX;
    ctx.setLineDash([0.3, 0.2]);
    ctx.stroke();
    ctx.setLineDash([]);
    return;
  }
  ctx.fillStyle = color;
  ctx.fill();
  const [dx, dy] = gaze(agent);
  ctx.fillStyle = cssVar(opts, "--surface");
  fillCircle(ctx, cx + dx * half * 0.7, y - dy * (half + HALF_SEGMENT) * 0.7, Math.min(0.1, half * 0.3));
}

// Side view: x left to right, y bottom to top, at the given depth z.
// opts: { z, overlay, selected, cssVar }
export function drawSideView(canvas, snap, info, opts) {
  const [sizeX, sizeY] = snap.shape;
  const z = opts.z;
  const ctx = fitCanvas(canvas, sizeX, sizeY);
  const img = ctx.createImageData(sizeX, sizeY);
  for (let y = 0; y < sizeY; y++) {
    const row = sizeY - 1 - y; // canvas row 0 is the top (y = Y - 1)
    for (let x = 0; x < sizeX; x++) {
      let rgb = materialColor(info, materialAt(snap, x, y, z), snap, x, y, z);
      const tint = overlayTint(opts, snap, opts.overlay, x, y, z);
      if (tint) rgb = blend(rgb, tint);
      const o = (row * sizeX + x) * 4;
      img.data[o] = rgb[0];
      img.data[o + 1] = rgb[1];
      img.data[o + 2] = rgb[2];
      img.data[o + 3] = 255;
    }
  }
  blitCells(ctx, img, sizeX, sizeY);

  // Agents on this slice: solid fill plus a facing mark. Agents one slice
  // away get a dashed outline only, so the slice stays readable.
  for (const agent of snap.agents) {
    if (!agent.alive) continue;
    const dz = Math.abs(agent.z - z);
    if (dz > 1 || agent.x < 0 || agent.y < 0 || agent.x >= sizeX || agent.y >= sizeY) continue;
    if (agent.pose) {
      drawSideBody(ctx, agent, z, sizeY, opts);
      continue;
    }
    const cx = agent.x, cy = sizeY - 1 - agent.y;
    ctx.strokeStyle = slotColor(opts, agent.slot);
    ctx.lineWidth = BACKING_PX;
    if (dz === 1) {
      ctx.setLineDash([0.4, 0.3]);
      frameCell(ctx, cx, cy, ctx.strokeStyle);
      ctx.setLineDash([]);
    } else {
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fillRect(cx, cy, 1, 1);
      ctx.fillStyle = cssVar(opts, "--surface");
      if (agent.facing === 0) ctx.fillRect(cx + 0.7, cy + 0.35, 0.3, 0.3); // +x: right
      else if (agent.facing === 2) ctx.fillRect(cx, cy + 0.35, 0.3, 0.3); // -x: left
      else if (agent.facing === 1) ctx.fillRect(cx + 0.35, cy + 0.35, 0.3, 0.3); // +z: into screen
      else {
        ctx.strokeStyle = cssVar(opts, "--surface"); // -z: ring out of screen
        ctx.beginPath();
        ctx.arc(cx + 0.5, cy + 0.5, 0.28, 0, 2 * Math.PI);
        ctx.stroke();
      }
    }
  }

  const sel = opts.selected;
  if (sel && sel.z === z && sel.x >= 0 && sel.y >= 0 && sel.x < sizeX && sel.y < sizeY) {
    frameCell(ctx, sel.x, sizeY - 1 - sel.y, cssVar(opts, "--text"));
  }
}

// Top view: x left to right, z top to bottom (row 0 is z = 0). Each column is
// shaded by its height. opts: { z, overlay, selected, cssVar }
export function drawTopView(canvas, snap, info, opts) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  const ctx = fitCanvas(canvas, sizeX, sizeZ);
  const img = ctx.createImageData(sizeX, sizeZ);
  const heightDenom = Math.max(1, sizeY - 2);
  for (let z = 0; z < sizeZ; z++) {
    for (let x = 0; x < sizeX; x++) {
      const top = topAt(snap, x, z);
      const factor = 0.45 + 0.55 * (top.topY / heightDenom);
      let rgb = materialColor(info, top.material, snap, x, top.topY, z).map((c) => Math.round(c * factor));
      const tint = overlayTint(opts, snap, opts.overlay, x, top.topY, z);
      if (tint) rgb = blend(rgb, tint);
      const o = (z * sizeX + x) * 4;
      img.data[o] = rgb[0];
      img.data[o + 1] = rgb[1];
      img.data[o + 2] = rgb[2];
      img.data[o + 3] = 255;
    }
  }
  blitCells(ctx, img, sizeX, sizeZ);

  // Hairline across the row of the active side-view slice.
  if (opts.z >= 0 && opts.z < sizeZ) {
    ctx.fillStyle = cssVar(opts, "--text");
    ctx.fillRect(0, opts.z, sizeX, 0.15);
  }

  // The outline in the top view follows the horizontal footprint.
  for (const agent of snap.agents) {
    if (!agent.alive) continue;
    if (agent.x < 0 || agent.z < 0 || agent.x >= sizeX || agent.z >= sizeZ) continue;
    ctx.fillStyle = slotColor(opts, agent.slot);
    if (agent.pose) {
      const [x, , z] = bodyCenter(agent);
      const [dx, , dz] = gaze(agent);
      fillCircle(ctx, x, z, BODY_RADIUS);
      ctx.fillStyle = cssVar(opts, "--surface");
      fillCircle(ctx, x + dx * BODY_RADIUS * 0.7, z + dz * BODY_RADIUS * 0.7, 0.1);
      continue;
    }
    const { x, z, facing } = agent;
    ctx.fillRect(x, z, 1, 1);
    ctx.strokeStyle = cssVar(opts, "--surface");
    ctx.lineWidth = BACKING_PX;
    ctx.beginPath();
    ctx.moveTo(x + 0.5, z + 0.5);
    ctx.lineTo(x + 0.5 + [0.4, 0, -0.4, 0][facing], z + 0.5 + [0, 0.4, 0, -0.4][facing]);
    ctx.stroke();
  }

  const sel = opts.selected;
  if (sel && sel.x >= 0 && sel.z >= 0 && sel.x < sizeX && sel.z < sizeZ) {
    frameCell(ctx, sel.x, sel.z, cssVar(opts, "--text"));
  }
}
