// The message raster: one row per agent and channel, one column per step. Values use a
// diverging scale (blue for positive, red for negative, gray at 0) with alpha by magnitude.
// Steps are bucketed to pixel columns when there are more steps than pixels (largest wins).
import { cssVar, seriesColor } from "../dom.js";
import { hexRgb, rgba } from "./map.js";

export function rasterSource(replay) {
  if (replay.arrays.sent && replay.channels) return { data: replay.arrays.sent, label: "sent" };
  if (replay.arrays.heard && replay.channels) return { data: replay.arrays.heard, label: "heard" };
  return null;
}

export function rasterMax(replay, source) {
  let m = 0;
  const data = source ? source.data : null;
  if (!data) return 1;
  for (const row of data) {
    for (const vec of row) {
      if (!vec) continue;
      for (const v of vec) m = Math.max(m, Math.abs(Number(v) || 0));
    }
  }
  return m || 1;
}

export function drawRaster(canvas, replay, step) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const source = rasterSource(replay);
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = cssVar("--surface-subtle") || seriesColor(0);
  ctx.fillRect(0, 0, W, H);
  if (!source || !replay.steps) return;
  const rows = replay.agents * replay.channels;
  if (!rows) return;
  const max = rasterMax(replay, source);
  const posColor = cssVar("--s0");
  const negColor = cssVar("--s4");
  const rowH = H / rows;
  const colW = W / replay.steps;
  // Bucket steps to whole pixels: each drawn column shows its strongest step in the bucket.
  const bucket = Math.max(1, Math.floor(replay.steps / Math.max(1, W)));
  const shown = Math.ceil(replay.steps / bucket);
  const shownW = W / shown;
  for (let a = 0; a < replay.agents; a++) {
    for (let c = 0; c < replay.channels; c++) {
      const y = (a * replay.channels + c) * rowH;
      for (let i = 0; i < shown; i++) {
        let v = 0;
        for (let t = i * bucket; t < Math.min(replay.steps, (i + 1) * bucket); t++) {
          const vec = source.data[t] && source.data[t][a];
          const val = vec ? Number(vec[c]) || 0 : 0;
          if (Math.abs(val) > Math.abs(v)) v = val;
        }
        if (!v) continue;
        ctx.fillStyle = rgba(v >= 0 ? posColor : negColor, Math.min(1, Math.abs(v) / max));
        ctx.fillRect(i * shownW, y, Math.max(1, shownW), Math.max(1, rowH));
      }
    }
  }
  // Current step marker.
  if (replay.steps > 1) {
    const x = (step / Math.max(1, replay.steps - 1)) * (W - 1);
    ctx.fillStyle = cssVar("--text");
    ctx.fillRect(x, 0, Math.max(1, W / 1000), H);
  }
}

export function sizeRaster(canvas, replay) {
  const w = canvas.clientWidth || 640;
  const dpr = window.devicePixelRatio || 1;
  const rows = Math.max(1, replay ? replay.agents * Math.max(1, replay.channels || 1) : 1);
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(8, Math.round(Math.max(24, rows * 3) * dpr));
}
