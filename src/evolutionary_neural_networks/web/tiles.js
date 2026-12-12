// Summary tiles (ADR 0008, section 3): one label, value, and context line per tile, plus an optional sparkline.
// The caller passes plain data; this module owns the markup and draws with textContent only, never innerHTML.
// Tile shape: { label, value, unit, context, spark, progress, empty }, where spark is an optional
// number array (last 50 drawn), unit renders muted and small after the value, and empty marks a
// missing value (the en dash) so it renders muted instead of bold.
// Two extensions are accepted and stay harmless with plainer renderers: `sparkline` aliases `spark`, and a
// numeric `progress` (a fraction 0..1, or { value, max }) draws a thin bar under the value.
import { cssVar } from "./dom.js";

const SPARK_POINTS = 50;

function progressFraction(progress) {
  let frac = null;
  if (typeof progress === "number" && Number.isFinite(progress)) frac = progress > 1 ? progress / 100 : progress;
  else if (progress && typeof progress === "object" && Number.isFinite(progress.value)
    && Number.isFinite(progress.max) && progress.max > 0) {
    frac = progress.value / progress.max;
  }
  return frac === null ? null : Math.min(1, Math.max(0, frac));
}

function drawSparkline(canvas, spark) {
  const values = spark.slice(-SPARK_POINTS);
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 160;
  const h = canvas.clientHeight || 32;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d");
  if (!g) return;
  g.scale(dpr, dpr);
  g.clearRect(0, 0, w, h);
  const points = [];
  values.forEach((v, i) => {
    if (Number.isFinite(v)) points.push([i, v]);
  });
  if (points.length < 2) return;
  let y0 = Infinity, y1 = -Infinity;
  for (const [, y] of points) {
    y0 = Math.min(y0, y);
    y1 = Math.max(y1, y);
  }
  if (y1 === y0) {
    y1 += 1;
    y0 -= 1;
  }
  const pad = 3;
  const iy0 = pad, iy1 = Math.max(pad, h - pad);
  const X = (i) => pad + (i / Math.max(1, values.length - 1)) * (Math.max(pad, w - pad) - pad);
  const Y = (y) => iy1 - ((y - y0) / (y1 - y0)) * (iy1 - iy0);
  g.strokeStyle = cssVar("--muted") || cssVar("--text");
  g.lineWidth = 1.5;
  g.beginPath();
  points.forEach(([i, y], n) => (n ? g.lineTo(X(i), Y(y)) : g.moveTo(X(i), Y(y))));
  g.stroke();
  const lastPoint = points[points.length - 1];
  g.fillStyle = g.strokeStyle;
  g.beginPath();
  g.arc(X(lastPoint[0]), Y(lastPoint[1]), 2.5, 0, Math.PI * 2);
  g.fill();
}

// One tile box: label, value (with optional unit), optional progress bar, optional sparkline
// canvas (registered in sparklines for the caller to draw), and the context line.
function buildTileBox(tile, sparklines) {
  const t = tile || {};
  const box = document.createElement("div");
  box.className = "tile";
  const label = document.createElement("div");
  label.className = "tile-label";
  label.textContent = String(t.label ?? "");
  const value = document.createElement("div");
  const valueText = String(t.value ?? "");
  // Long values (e.g. the two social-effect drops) wrap instead of truncating; short values stay one-line.
  const longClass = valueText.length > 18 ? " tile-long" : "";
  value.className = (t.empty || valueText === "–" ? "tile-value empty" : "tile-value") + longClass;
  value.textContent = valueText;
  if (t.unit) {
    value.appendChild(document.createTextNode(" "));
    const unit = document.createElement("span");
    unit.className = "tile-unit";
    unit.textContent = String(t.unit);
    value.appendChild(unit);
  }
  box.append(label, value);
  const frac = progressFraction(t.progress);
  if (frac !== null) {
    const bar = document.createElement("div");
    bar.className = "tile-progress";
    const fill = document.createElement("div");
    fill.style.width = `${Math.round(frac * 100)}%`;
    bar.appendChild(fill);
    box.appendChild(bar);
  }
  const spark = t.spark ?? t.sparkline;
  if (Array.isArray(spark) && spark.length) {
    const canvas = document.createElement("canvas");
    canvas.className = "tile-spark";
    canvas.setAttribute("aria-hidden", "true");
    box.appendChild(canvas);
    sparklines.push([canvas, spark]);
  }
  const contextText = String(t.context ?? "");
  if (contextText) {
    const context = document.createElement("div");
    context.className = "tile-context";
    context.textContent = contextText;
    box.appendChild(context);
  }
  return box;
}

// Rebuilds the tiles inside el from [{ label, value, context, spark }]. Label, value, and context are
// strings (callers pass the en dash with empty: true themselves when a datum is absent).
export function mountTiles(el, tiles) {
  if (!el) return;
  el.textContent = "";
  const wrap = document.createElement("div");
  wrap.className = "tiles";
  const sparklines = [];
  for (const tile of Array.isArray(tiles) ? tiles : []) wrap.appendChild(buildTileBox(tile, sparklines));
  el.appendChild(wrap);
  // Draw after attaching, so each canvas has its laid-out size. Redraw on window resize so
  // sparklines do not stretch when the grid reflows; replace any listener from a prior mount.
  const redraw = () => {
    for (const [canvas, spark] of sparklines) drawSparkline(canvas, spark);
  };
  if (el._tileRedraw) window.removeEventListener("resize", el._tileRedraw);
  el._tileRedraw = redraw;
  window.addEventListener("resize", redraw);
  redraw();
}
