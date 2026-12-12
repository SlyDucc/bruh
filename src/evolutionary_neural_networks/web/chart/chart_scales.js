// Chart scales and series normalization for the SVG chart module: pure helpers that
// turn series/options into domains, ticks, and formatted labels, plus the shared
// link-peer registry that keeps linked charts in sync.
import { seriesColor } from "../dom.js";

const SVG_NS = "http://www.w3.org/2000/svg";
export const BAND_OPACITY = 0.1;
export const MARKER_RADIUS = 4; // 8 px markers
export const linkPeers = new WeakMap(); // link object -> Set of chart records

export function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}
export function normZero(v) {
  return Object.is(v, -0) ? 0 : v;
}
export function fmtVal(v) {
  if (!isFiniteNum(v)) return "–";
  const val = normZero(v);
  if (Number.isInteger(val)) return val.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return normZero(Number(val.toPrecision(3))).toLocaleString(undefined, { maximumFractionDigits: 3 });
}
export function fmtTick(v, step) {
  if (!isFiniteNum(v)) return "";
  const val = normZero(v);
  const abs = Math.abs(val);
  if (abs >= 1e6) {
    const q = normZero(Number((val / 1e6).toPrecision(3)));
    return `${q.toLocaleString(undefined, { maximumFractionDigits: 3 })}M`;
  }
  if (abs >= 1e3) {
    const q = normZero(Number((val / 1e3).toPrecision(3)));
    return `${q.toLocaleString(undefined, { maximumFractionDigits: 3 })}k`;
  }
  const decimals = step > 0 ? Math.min(6, Math.max(0, -Math.floor(Math.log10(step)))) : 0;
  return normZero(Number(val.toFixed(decimals))).toLocaleString(undefined, { maximumFractionDigits: decimals });
}
export function niceCeil(v) {
  // Next 1/2/5 x 10^n candidate strictly above v, leaving headroom above the top line.
  if (!isFiniteNum(v) || v <= 0) return v;
  const mag = 10 ** Math.floor(Math.log10(v));
  for (const c of [1, 2, 5, 10]) if (c * mag > v * (1 + 1e-9)) return c * mag;
  return 10 * mag;
}
export function niceFloor(v) {
  if (!isFiniteNum(v) || v === 0) return v;
  if (v < 0) return -niceCeil(-v);
  const mag = 10 ** Math.floor(Math.log10(v));
  for (const c of [5, 2, 1]) if (c * mag < v * (1 - 1e-9)) return c * mag;
  return (5 * mag) / 10;
}
export function niceTicks(lo, hi, count) {
  if (!(hi > lo)) return { ticks: [lo], step: 1 };
  const rawStep = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(rawStep));
  const norm = rawStep / mag;
  let step = norm >= 5 ? 5 * mag : norm >= 2.5 ? 2 * mag : norm >= 1.5 ? mag : mag;
  const gen = (s) => {
    const out = [];
    for (let v = Math.ceil(lo / s) * s; v <= hi + s * 1e-9; v += s) out.push(v);
    return out;
  };
  let ticks = gen(step);
  while (ticks.length > 7) { step *= 2; ticks = gen(step); }
  while (ticks.length > 1 && ticks.length < 3) { step /= 2; ticks = gen(step); }
  return { ticks, step };
}
export function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== null) node.textContent = text;
  return node;
}
export function el(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null) node.textContent = text;
  return node;
}
export function normalizeRange(rng) {
  if (rng === null || rng === undefined) return null;
  let x0, x1;
  if (Array.isArray(rng)) [x0, x1] = rng;
  else if (typeof rng === "object") {
    x0 = rng.x0 ?? rng.min;
    x1 = rng.x1 ?? rng.max;
  }
  x0 = Number(x0); x1 = Number(x1);
  if (!Number.isFinite(x0) || !Number.isFinite(x1) || x0 === x1) return null;
  return { x0: Math.min(x0, x1), x1: Math.max(x0, x1) };
}
export function normalizeBandPoints(s) {
  const raw = s.bandPoints ?? (Array.isArray(s.band) && s.band.length && Array.isArray(s.band[0]) ? s.band : null);
  if (Array.isArray(raw)) {
    return raw
      .map((p) => [Number(p?.[0]), Number(p?.[1]), Number(p?.[2])])
      .filter((p) => p.every(Number.isFinite))
      .sort((a, b) => a[0] - b[0]);
  }
  if (s.band && typeof s.band === "object" && Array.isArray(s.band.lo) && Array.isArray(s.band.hi)) {
    const lo = new Map(s.band.lo.map((p) => [Number(p[0]), Number(p[1])]));
    return s.band.hi
      .map((p) => [Number(p[0]), lo.get(Number(p[0])), Number(p[1])])
      .filter((p) => p.every(Number.isFinite))
      .sort((a, b) => a[0] - b[0]);
  }
  return [];
}
export function seriesWidth(s) {
  const raw = s?.width ?? s?.strokeWidth;
  const n = Number(raw);
  return raw !== undefined && raw !== null && raw !== "" && Number.isFinite(n) ? n : undefined;
}
export function normalizeSeries(series) {
  if (!Array.isArray(series)) return [];
  return series.map((s, i) => ({
    name: String(s?.name ?? ""),
    color: typeof s?.color === "string" && s.color ? s.color : seriesColor(i),
    width: seriesWidth(s ?? {}),
    points: (Array.isArray(s?.points) ? s.points : [])
      .map((p) => [Number(p?.[0]), p?.[1] === null || p?.[1] === undefined ? null : Number(p[1])])
      .filter((p) => Number.isFinite(p[0])),
    bandPoints: normalizeBandPoints(s ?? {}),
  }));
}
export function ensureChartCss() {
  if (typeof document === "undefined" || document.querySelector("link[data-enn-chart-css]")) return;
  const link = el("link");
  link.rel = "stylesheet";
  link.href = new URL("./chart.css", import.meta.url).href;
  link.dataset.ennChartCss = "";
  document.head.appendChild(link);
}

export function visibleSeries(s) {
  return s.state.series.filter((ser) => !s.state.hiddenNames.has(ser.name));
}

export function allX(s) {
  const xs = new Set();
  for (const ser of visibleSeries(s)) for (const [x, y] of ser.points) if (isFiniteNum(y)) xs.add(x);
  return [...xs].sort((a, b) => a - b);
}

export function valueAt(s, ser, x) {
  const { state } = s;
  const pts = ser.points.filter((p) => isFiniteNum(p[1]));
  if (!pts.length || x < pts[0][0] || x > pts[pts.length - 1][0]) return null;
  for (let i = 0; i < pts.length; i++) {
    if (pts[i][0] === x) return pts[i][1];
    if (pts[i][0] > x && i > 0) {
      const [xa, ya] = pts[i - 1], [xb, yb] = pts[i];
      return xb === xa ? ya : ya + ((yb - ya) * (x - xa)) / (xb - xa);
    }
  }
  return null;
}

export function nearestSnap(s, x) {
  const { state } = s;
  const xs = allX(s);
  if (!xs.length || !Number.isFinite(x)) return null;
  let best = xs[0], bestD = Math.abs(xs[0] - x);
  for (const v of xs) {
    const d = Math.abs(v - x);
    if (d < bestD) { best = v; bestD = d; }
  }
  return best;
}

export function bandColorFor(s, ser) {
  const { opts } = s;
  const b = opts.band;
  if (b && typeof b.color === "string" && b.color && (!b.name || b.name === ser.name)) return b.color;
  return ser.color;
}

export function dataDomain(s) {
  const { state } = s;
  let x0 = Infinity, x1 = -Infinity;
  for (const s of state.series) {
    for (const [x, y] of s.points) if (isFiniteNum(y)) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
    for (const [x] of s.bandPoints) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
  }
  return Number.isFinite(x0) ? { x0, x1 } : null;
}

export function effectiveDomain(s) {
  const { state, link } = s;
  const full = dataDomain(s) ?? { x0: 0, x1: 1 };
  const rng = state.range ?? normalizeRange(link?.range);
  if (!rng) return { ...full, full };
  const x0 = Math.max(rng.x0, full.x0), x1 = Math.min(rng.x1, full.x1);
  return x0 < x1 ? { x0, x1, full } : { ...full, full };
}

export function rangesEqual(a, b) {
  if (!a || !b) return a === b;
  return a.x0 === b.x0 && a.x1 === b.x1;
}

