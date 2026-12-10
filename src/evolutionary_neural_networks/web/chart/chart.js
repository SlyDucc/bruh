// SVG line chart module (ADR 0008, section 4). No other module draws charts.
//
// API:
//   createChart(el, opts) -> { setData(series), setRange(rng), getRange(), destroy() }
//   opts = {
//     xTitle, yTitle,
//     refLines: [{ value, label, orientation? }],   // horizontal by default; "vertical" for an x value
//     band: { name, color },                        // optional band color override (see below)
//     markers: [x, ...],                            // x positions that get an 8 px marker
//     link: sharedObject,                           // optional; charts sharing it sync range (and hover)
//     yMin, yMax, height, emptyText                 // optional extras, not part of the core contract
//   }
//   series = [{ name, color, points: [[x, y], ...], bandPoints?: [[x, lo, hi], ...] }]
//     color is a CSS hex value from seriesColor() in ../dom.js.
//     A series may instead carry band: [[x, lo, hi], ...] or band: { lo: [[x,y]...], hi: [[x,y]...] }.
//     The band is filled at 10% opacity in its host series color, unless opts.band.color is set and
//     opts.band.name is empty or matches the series name, in which case that color is used.
//
// Range: getRange() returns { x0, x1 } or null for the full domain. setRange accepts
// { x0, x1 }, { min, max }, [x0, x1], or null (reset). Dragging sets link.range to { x0, x1 }
// (or null on reset) and every chart created with the same link object follows.
// All data reaches the DOM through textContent or element properties, never innerHTML.
import { cssVar, seriesColor } from "../dom.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const BAND_OPACITY = 0.1;
const MARKER_RADIUS = 4; // 8 px markers
const linkPeers = new WeakMap(); // link object -> Set of chart records

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}
function normZero(v) {
  return Object.is(v, -0) ? 0 : v;
}
function fmtVal(v) {
  if (!isFiniteNum(v)) return "–";
  const val = normZero(v);
  if (Number.isInteger(val)) return val.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return normZero(Number(val.toPrecision(3))).toLocaleString(undefined, { maximumFractionDigits: 3 });
}
function fmtTick(v, step) {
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
function niceCeil(v) {
  // Next 1/2/5 x 10^n candidate strictly above v, leaving headroom above the top line.
  if (!isFiniteNum(v) || v <= 0) return v;
  const mag = 10 ** Math.floor(Math.log10(v));
  for (const c of [1, 2, 5, 10]) if (c * mag > v * (1 + 1e-9)) return c * mag;
  return 10 * mag;
}
function niceFloor(v) {
  if (!isFiniteNum(v) || v === 0) return v;
  if (v < 0) return -niceCeil(-v);
  const mag = 10 ** Math.floor(Math.log10(v));
  for (const c of [5, 2, 1]) if (c * mag < v * (1 - 1e-9)) return c * mag;
  return (5 * mag) / 10;
}
function niceTicks(lo, hi, count) {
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
function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== null) node.textContent = text;
  return node;
}
function el(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null) node.textContent = text;
  return node;
}
function normalizeRange(rng) {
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
function normalizeBandPoints(s) {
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
function seriesWidth(s) {
  const raw = s?.width ?? s?.strokeWidth;
  const n = Number(raw);
  return raw !== undefined && raw !== null && raw !== "" && Number.isFinite(n) ? n : undefined;
}
function normalizeSeries(series) {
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
function ensureChartCss() {
  if (typeof document === "undefined" || document.querySelector("link[data-enn-chart-css]")) return;
  const link = el("link");
  link.rel = "stylesheet";
  link.href = new URL("./chart.css", import.meta.url).href;
  link.dataset.ennChartCss = "";
  document.head.appendChild(link);
}

export function createChart(host, opts = {}) {
  if (!host) throw new Error("createChart: host element is required");
  ensureChartCss();
  const xTitle = opts.xTitle ?? "";
  const yTitle = opts.yTitle ?? "";
  const refLines = Array.isArray(opts.refLines) ? opts.refLines : [];
  const markers = (Array.isArray(opts.markers) ? opts.markers : []).map(Number).filter(Number.isFinite);
  const link = opts.link && typeof opts.link === "object" ? opts.link : null;
  const controller = new AbortController();
  const { signal } = controller;
  let destroyed = false;

  const state = {
    series: [],
    hiddenNames: new Set(),
    range: normalizeRange(link?.range),
    snapX: null,
    hoverFromLink: false,
    tableMode: false,
    scale: null, // { X, Y, x0, x1, y0, y1, L, R, T, B, w, h, plotW, plotH }
    drag: null, // { startClientX, startX, curX } in data coords for start/cur
  };

  const root = el("div", "enn-chart");
  root.tabIndex = 0;
  root.setAttribute("aria-label", [yTitle, xTitle].filter(Boolean).join(", ") || "Chart");
  const toolbar = el("div", "enn-chart-toolbar");
  const legend = el("div", "enn-chart-legend");
  const tableBtn = el("button", "enn-chart-table-btn", "Table");
  tableBtn.type = "button";
  tableBtn.setAttribute("aria-pressed", "false");
  toolbar.append(legend, tableBtn);
  const plot = el("div", "enn-chart-plot");
  const svg = svgEl("svg", { class: "enn-chart-svg", role: "img" });
  const tooltip = el("div", "enn-chart-tooltip");
  tooltip.setAttribute("role", "tooltip");
  tooltip.hidden = true;
  const tableWrap = el("div", "enn-chart-table-wrap");
  tableWrap.hidden = true;
  plot.append(svg, tooltip, tableWrap);
  root.append(toolbar, plot);
  host.appendChild(root);

  const visibleSeries = () => state.series.filter((s) => !state.hiddenNames.has(s.name));
  const allX = () => {
    const xs = new Set();
    for (const s of visibleSeries()) for (const [x, y] of s.points) if (isFiniteNum(y)) xs.add(x);
    return [...xs].sort((a, b) => a - b);
  };
  function valueAt(s, x) {
    const pts = s.points.filter((p) => isFiniteNum(p[1]));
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
  function nearestSnap(x) {
    const xs = allX();
    if (!xs.length || !Number.isFinite(x)) return null;
    let best = xs[0], bestD = Math.abs(xs[0] - x);
    for (const v of xs) {
      const d = Math.abs(v - x);
      if (d < bestD) { best = v; bestD = d; }
    }
    return best;
  }
  function bandColorFor(s) {
    const b = opts.band;
    if (b && typeof b.color === "string" && b.color && (!b.name || b.name === s.name)) return b.color;
    return s.color;
  }
  function dataDomain() {
    let x0 = Infinity, x1 = -Infinity;
    for (const s of state.series) {
      for (const [x, y] of s.points) if (isFiniteNum(y)) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
      for (const [x] of s.bandPoints) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
    }
    return Number.isFinite(x0) ? { x0, x1 } : null;
  }
  function effectiveDomain() {
    const full = dataDomain() ?? { x0: 0, x1: 1 };
    const rng = state.range ?? normalizeRange(link?.range);
    if (!rng) return { ...full, full };
    const x0 = Math.max(rng.x0, full.x0), x1 = Math.min(rng.x1, full.x1);
    return x0 < x1 ? { x0, x1, full } : { ...full, full };
  }

  function render() {
    if (destroyed) return;
    // External writers may assign link.range directly (including null to reset); adopt it on the next render.
    if (link && !rangesEqual(state.range, normalizeRange(link.range))) {
      state.range = normalizeRange(link.range);
    }
    const w = Math.max(280, Math.round(host.clientWidth || root.clientWidth || 640));
    const L = 58, R = 14, T = 18, B = xTitle ? 46 : 32;
    const hasPoints = visibleSeries().some((s) => s.points.some((p) => isFiniteNum(p[1]))
      || s.bandPoints.length);
    if (!hasPoints) {
      // Empty chart: no axes or grid, one muted line in a 120 px plot area.
      const h = T + B + 120;
      const plotW = w - L - R, plotH = 120;
      const X = (x) => L + x * plotW;
      const Y = (y) => T + (1 - y) * plotH;
      state.scale = { X, Y, x0: 0, x1: 1, y0: 0, y1: 1, L, R, T, B, w, h, plotW, plotH };
      svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      svg.removeAttribute("width");
      svg.removeAttribute("height");
      svg.hidden = state.tableMode;
      tooltip.hidden = true;
      svg.replaceChildren();
      if (!state.tableMode) {
        const mutedCol = cssVar("--muted") || "currentColor";
        svg.appendChild(svgEl("text", {
          x: L + 8, y: T + 20, class: "enn-chart-tick", fill: mutedCol,
        }, opts.emptyText ?? "no data yet"));
      }
      renderLegend();
      if (state.tableMode) renderTable();
      return;
    }
    const h = Math.max(160, Math.round(Number(opts.height) || 240));
    const plotW = w - L - R, plotH = h - T - B;
    let { x0, x1 } = effectiveDomain();
    // Single-x data (e.g. one ablation generation) has a degenerate domain: pad it
    // symmetrically so the point sits at plot center, and force a tick at its x below.
    let forcedTick = null;
    if (!(x1 > x0)) {
      forcedTick = x0;
      const pad = Math.abs(x0) * 0.1 || 1;
      x0 -= pad;
      x1 += pad;
    }
    let y0 = opts.yMin !== null && opts.yMin !== undefined ? Number(opts.yMin) : Infinity;
    let y1 = opts.yMax !== null && opts.yMax !== undefined ? Number(opts.yMax) : -Infinity;
    const consider = (x, y) => {
      if (x >= x0 && x <= x1 && isFiniteNum(y)) { y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    };
    for (const s of visibleSeries()) {
      for (const [x, y] of s.points) consider(x, y);
      for (const [x, lo, hi] of s.bandPoints) { consider(x, lo); consider(x, hi); }
    }
    // Horizontal reference lines join the domain, so one above the data still draws.
    for (const ref of refLines) {
      if (ref?.orientation === "vertical" || ref?.axis === "x") continue;
      const value = Number(ref?.value);
      if (Number.isFinite(value)) consider(x0, value);
    }
    if (!Number.isFinite(y0)) { y0 = 0; y1 = 1; }
    if (y1 === y0) { const pad = Math.abs(y1) * 0.1 || 1; y1 += pad; y0 -= pad; }
    // Extend unfixed ends to the next nice tick (1/2/5 x 10^n).
    const yMinFixed = opts.yMin !== null && opts.yMin !== undefined && Number.isFinite(Number(opts.yMin));
    const yMaxFixed = opts.yMax !== null && opts.yMax !== undefined && Number.isFinite(Number(opts.yMax));
    if (!yMaxFixed) y1 = niceCeil(y1);
    if (!yMinFixed) y0 = niceFloor(y0);
    if (!(y1 > y0)) y1 = y0 + (Math.abs(y0) * 0.1 || 1);
    const X = (x) => L + ((x - x0) / (x1 - x0)) * plotW;
    const Y = (y) => T + (1 - (y - y0) / (y1 - y0)) * plotH;
    state.scale = { X, Y, x0, x1, y0, y1, L, R, T, B, w, h, plotW, plotH };
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.removeAttribute("width");
    svg.removeAttribute("height");
    svg.hidden = state.tableMode;
    svg.replaceChildren();

    const lineCol = cssVar("--line") || "currentColor";
    const strongCol = cssVar("--line-strong") || lineCol;
    const mutedCol = cssVar("--muted") || "currentColor";
    const textCol = cssVar("--text") || "currentColor";
    const surfaceCol = cssVar("--surface") || "transparent";

    // Grid: solid 1 px hairlines on both axes.
    const xTicks = forcedTick !== null ? { ticks: [forcedTick], step: 1 } : niceTicks(x0, x1, 5);
    const yTicks = niceTicks(y0, y1, 4);
    for (const v of yTicks.ticks) {
      const y = Y(v);
      svg.appendChild(svgEl("line", {
        x1: L, x2: L + plotW, y1: y, y2: y, class: "enn-chart-grid", stroke: lineCol, "stroke-width": 1,
      }));
      svg.appendChild(svgEl("text", {
        x: L - 6, y: y + 3, "text-anchor": "end", class: "enn-chart-tick", fill: mutedCol,
      }, fmtTick(v, yTicks.step)));
    }
    xTicks.ticks.forEach((v, i) => {
      const x = X(v);
      svg.appendChild(svgEl("line", {
        x1: x, x2: x, y1: T, y2: T + plotH, class: "enn-chart-grid", stroke: lineCol, "stroke-width": 1,
      }));
      svg.appendChild(svgEl("text", {
        x, y: T + plotH + 15,
        "text-anchor": i === xTicks.ticks.length - 1 && xTicks.ticks.length > 1 ? "end" : "middle",
        class: "enn-chart-tick", fill: mutedCol,
      }, fmtTick(v, xTicks.step)));
    });
    // Axis baselines.
    svg.appendChild(svgEl("line", {
      x1: L, x2: L + plotW, y1: T + plotH, y2: T + plotH, stroke: strongCol, "stroke-width": 1,
    }));
    svg.appendChild(svgEl("line", { x1: L, x2: L, y1: T, y2: T + plotH, stroke: strongCol, "stroke-width": 1 }));

    // Bands first so lines draw on top.
    for (const s of visibleSeries()) {
      if (!s.bandPoints.length) continue;
      const pts = s.bandPoints.filter(([x]) => x >= x0 && x <= x1);
      if (pts.length < 2) continue;
      const fwd = pts.map(([x, , hi]) => `${X(x).toFixed(1)},${Y(hi).toFixed(1)}`).join(" ");
      const rev = [...pts].reverse().map(([x, lo]) => `${X(x).toFixed(1)},${Y(lo).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polygon", {
        points: `${fwd} ${rev}`, class: "enn-chart-band", fill: bandColorFor(s),
        "fill-opacity": BAND_OPACITY, stroke: "none",
      }));
    }
    // Series lines in reverse legend order (first legend entry ends on top), broken at
    // non-finite values. A series with over 150 points in view thins to 1.25 px.
    for (const s of [...visibleSeries()].reverse()) {
      let d = "", pen = false, inView = 0;
      for (const [x, y] of s.points) {
        if (!isFiniteNum(y) || x < x0 || x > x1) { pen = false; continue; }
        inView++;
        d += `${pen ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`;
        pen = true;
      }
      if (d) {
        const strokeWidth = isFiniteNum(s.width) ? s.width : (inView > 150 ? 1.25 : 2);
        svg.appendChild(svgEl("path", {
          d, class: "enn-chart-line", fill: "none", stroke: s.color, "stroke-width": strokeWidth,
          "stroke-linejoin": "round", "stroke-linecap": "round",
        }));
      }
    }
    // Markers: 8 px circles only at opts.markers x positions with an exact point.
    for (const s of visibleSeries()) {
      const byX = new Map(s.points.filter((p) => isFiniteNum(p[1])).map((p) => [p[0], p[1]]));
      for (const mx of markers) {
        if (!byX.has(mx) || mx < x0 || mx > x1) continue;
        svg.appendChild(svgEl("circle", {
          cx: X(mx), cy: Y(byX.get(mx)), r: MARKER_RADIUS, class: "enn-chart-marker",
          fill: s.color, stroke: surfaceCol, "stroke-width": 1,
        }));
      }
    }
    // Reference lines: horizontal by default (value on y), vertical when orientation says so.
    for (const ref of refLines) {
      const value = Number(ref?.value);
      if (!Number.isFinite(value)) continue;
      const hasLabel = ref.label !== null && ref.label !== undefined && ref.label !== "";
      const label = hasLabel ? String(ref.label) : fmtVal(value);
      const vertical = ref.orientation === "vertical" || ref.axis === "x";
      if (vertical) {
        if (value < x0 || value > x1) continue;
        const x = X(value);
        svg.appendChild(svgEl("line", {
          x1: x, x2: x, y1: T, y2: T + plotH, class: "enn-chart-ref", stroke: strongCol,
          "stroke-width": 1, "stroke-dasharray": "3 3",
        }));
        // Keep the label inside the plot: near the right edge, right-align it left of the line.
        const nearRight = x + 4 + label.length * 7 > L + plotW - 2;
        svg.appendChild(svgEl("text", {
          x: nearRight ? x - 4 : x + 4, y: T - 4,
          "text-anchor": nearRight ? "end" : "start", class: "enn-chart-ref-label", fill: mutedCol,
        }, label));
      } else {
        // Never skipped: an out-of-domain reference sits on the nearest plot edge,
        // with its label clamped inside the plot.
        const y = Math.max(T, Math.min(T + plotH, Y(value)));
        svg.appendChild(svgEl("line", {
          x1: L, x2: L + plotW, y1: y, y2: y, class: "enn-chart-ref", stroke: strongCol,
          "stroke-width": 1, "stroke-dasharray": "3 3",
        }));
        svg.appendChild(svgEl("text", {
          x: L + plotW - 4, y: Math.max(T + 10, Math.min(T + plotH - 2, y - 4)),
          "text-anchor": "end", class: "enn-chart-ref-label", fill: mutedCol,
        }, label));
      }
    }
    // Axis titles.
    if (yTitle) {
      svg.appendChild(svgEl("text", {
        x: 14, y: T + plotH / 2, "text-anchor": "middle", class: "enn-chart-axis-title",
        fill: textCol, transform: `rotate(-90 14 ${T + plotH / 2})`,
      }, yTitle));
    }
    if (xTitle) {
      svg.appendChild(svgEl("text", {
        x: L + plotW / 2, y: h - 4, "text-anchor": "middle",
        class: "enn-chart-axis-title", fill: textCol,
      }, xTitle));
    }
    // Crosshair group, rebuilt by updateCrosshair().
    const g = svgEl("g", { class: "enn-chart-crosshair" });
    g.hidden = true;
    svg.appendChild(g);
    if (state.drag) drawDragRect();
    renderLegend();
    if (state.tableMode) renderTable();
    updateCrosshair();
  }
  function rangesEqual(a, b) {
    if (!a || !b) return a === b;
    return a.x0 === b.x0 && a.x1 === b.x1;
  }

  function drawDragRect() {
    if (!state.drag || !state.scale) return;
    const { X, x0, x1 } = state.scale;
    const a = Math.max(x0, Math.min(state.drag.startX, state.drag.curX));
    const b = Math.min(x1, Math.max(state.drag.startX, state.drag.curX));
    if (!(b > a)) return;
    const rect = svgEl("rect", {
      x: X(a), y: state.scale.T, width: X(b) - X(a), height: state.scale.plotH,
      class: "enn-chart-drag", fill: cssVar("--accent") || "currentColor", "fill-opacity": 0.08,
      stroke: cssVar("--accent") || "currentColor", "stroke-width": 1,
    });
    svg.appendChild(rect);
  }
  function rowWithinHalfStep(x) {
    const xs = allX();
    if (!xs.length || !Number.isFinite(x)) return false;
    if (xs.length === 1) return x === xs[0];
    const diffs = [];
    for (let i = 1; i < xs.length; i++) if (xs[i] > xs[i - 1]) diffs.push(xs[i] - xs[i - 1]);
    if (!diffs.length) return false;
    diffs.sort((a, b) => a - b);
    const step = diffs[Math.floor(diffs.length / 2)];
    let best = Infinity;
    for (const v of xs) best = Math.min(best, Math.abs(v - x));
    return best <= step / 2 + 1e-9;
  }
  function updateCrosshair() {
    const g = svg.querySelector(".enn-chart-crosshair");
    if (!g) return;
    const sc = state.scale;
    if (state.snapX === null || !sc || state.tableMode) {
      g.hidden = true;
      tooltip.hidden = true;
      return;
    }
    const x = state.snapX;
    if (x < sc.x0 || x > sc.x1) { g.hidden = true; tooltip.hidden = true; return; }
    if (state.hoverFromLink) {
      // Linked charts draw only the crosshair line: no tooltip, no snap markers.
      // Suppress it when this chart has no row within half a step of the hover x.
      if (!rowWithinHalfStep(x)) { g.hidden = true; tooltip.hidden = true; return; }
      g.replaceChildren();
      const px = sc.X(x);
      g.appendChild(svgEl("line", {
        x1: px, x2: px, y1: sc.T, y2: sc.T + sc.plotH, class: "enn-chart-cross-line",
        stroke: cssVar("--line-strong") || "currentColor", "stroke-width": 1, "stroke-dasharray": "3 3",
      }));
      g.hidden = false;
      tooltip.hidden = true;
      return;
    }
    g.replaceChildren();
    const px = sc.X(x);
    g.appendChild(svgEl("line", {
      x1: px, x2: px, y1: sc.T, y2: sc.T + sc.plotH, class: "enn-chart-cross-line",
      stroke: cssVar("--line-strong") || "currentColor", "stroke-width": 1, "stroke-dasharray": "3 3",
    }));
    const rows = [];
    for (const s of visibleSeries()) {
      const v = valueAt(s, x);
      if (v === null) continue;
      rows.push({ s, v });
      g.appendChild(svgEl("circle", {
        cx: px, cy: sc.Y(v), r: 3.5, class: "enn-chart-cross-dot", fill: s.color,
        stroke: cssVar("--surface") || "transparent", "stroke-width": 1,
      }));
    }
    g.hidden = false;
    if (!rows.length) { tooltip.hidden = true; return; }
    // Single tooltip: x heading, then one row per series with value first and name second.
    tooltip.replaceChildren();
    const head = el("div", "enn-chart-tooltip-head", `${xTitle ? `${xTitle}: ` : ""}${fmtVal(x)}`);
    tooltip.appendChild(head);
    for (const { s, v } of rows) {
      const row = el("div", "enn-chart-tooltip-row");
      const key = el("span", "enn-chart-tooltip-key");
      key.style.background = s.color;
      const val = el("span", "enn-chart-tooltip-value", fmtVal(v));
      const name = el("span", "enn-chart-tooltip-name", s.name);
      row.append(key, val, name);
      tooltip.appendChild(row);
    }
    tooltip.hidden = false;
    const plotWpx = plot.clientWidth || sc.w;
    const localX = ((px / sc.w) * (svg.getBoundingClientRect().width || sc.w));
    const tipW = Math.min(tooltip.offsetWidth || 180, plotWpx - 8);
    let left = localX + 12;
    if (left + tipW > plotWpx - 4) left = Math.max(4, localX - tipW - 12);
    if (document.activeElement === root || root.contains(document.activeElement)) {
      left = Math.min(left, Math.max(4, plotWpx - tipW - 4));
    }
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${sc.T + 4}px`;
  }
  function setSnap(x, broadcast = true) {
    const wasLinked = state.hoverFromLink;
    state.hoverFromLink = false;
    const snapped = x === null ? null : nearestSnap(x);
    if (snapped === state.snapX && !wasLinked) { updateCrosshair(); return; }
    state.snapX = snapped;
    updateCrosshair();
    if (broadcast && link && linkPeers.has(link)) {
      for (const peer of linkPeers.get(link)) if (peer !== record) peer.setHover(snapped);
    }
  }
  function renderLegend() {
    legend.replaceChildren();
    if (state.series.length < 2) return;
    for (const s of state.series) {
      const hiddenS = state.hiddenNames.has(s.name);
      const btn = el("button", "enn-chart-legend-item" + (hiddenS ? " is-hidden" : ""));
      btn.type = "button";
      btn.setAttribute("aria-pressed", String(!hiddenS));
      const key = el("span", "enn-chart-legend-key");
      if (!hiddenS) {
        key.style.borderTopColor = s.color;
        key.style.background = s.color;
      }
      const label = el("span", "enn-chart-legend-label", s.name);
      btn.append(key, label);
      btn.addEventListener("click", () => {
        if (state.hiddenNames.has(s.name)) state.hiddenNames.delete(s.name);
        else state.hiddenNames.add(s.name);
        if (state.snapX !== null && !state.hoverFromLink) state.snapX = nearestSnap(state.snapX);
        render();
      }, { signal });
      legend.appendChild(btn);
    }
  }
  function renderTable() {
    const { x0, x1 } = effectiveDomain();
    const cols = visibleSeries();
    const xs = new Set();
    for (const s of cols) for (const [x, y] of s.points) if (isFiniteNum(y) && x >= x0 && x <= x1) xs.add(x);
    const sorted = [...xs].sort((a, b) => a - b);
    const table = el("table", "enn-chart-table");
    const thead = el("thead");
    const headRow = el("tr");
    const xHead = el("th", "", xTitle || "x");
    xHead.scope = "col";
    headRow.appendChild(xHead);
    for (const s of cols) {
      const th = el("th", "", s.name);
      th.scope = "col";
      headRow.appendChild(th);
    }
    thead.appendChild(headRow);
    const tbody = el("tbody");
    const lookups = cols.map((s) => new Map(s.points.filter((p) => isFiniteNum(p[1])).map((p) => [p[0], p[1]])));
    for (const x of sorted) {
      const tr = el("tr");
      tr.appendChild(el("td", "", fmtVal(x)));
      for (const map of lookups) tr.appendChild(el("td", "", map.has(x) ? fmtVal(map.get(x)) : "–"));
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    tableWrap.replaceChildren(table);
  }
  function setTableMode(on) {
    state.tableMode = on;
    tableBtn.textContent = on ? "Chart" : "Table";
    tableBtn.setAttribute("aria-pressed", String(on));
    tableWrap.hidden = !on;
    svg.hidden = on;
    if (on) {
      tooltip.hidden = true;
      const g = svg.querySelector(".enn-chart-crosshair");
      if (g) g.hidden = true;
      renderTable();
    } else updateCrosshair();
  }
  tableBtn.addEventListener("click", () => setTableMode(!state.tableMode), { signal });

  function applyRange(rng, broadcast = true) {
    state.range = normalizeRange(rng);
    if (link) link.range = state.range ? { ...state.range } : null;
    if (state.snapX !== null && state.range && !state.hoverFromLink) {
      const snapped = nearestSnap(state.snapX);
      state.snapX = snapped;
    }
    render();
    if (broadcast && link && linkPeers.has(link)) {
      for (const peer of linkPeers.get(link)) {
        if (peer !== record) peer.applyRange(state.range ? { ...state.range } : null, false);
      }
    }
  }
  const record = {
    applyRange: (rng) => applyRange(rng, false),
    setHover: (x) => {
      state.hoverFromLink = x !== null;
      state.snapX = x === null ? null : x;
      updateCrosshair();
    },
  };
  if (link) {
    if (!linkPeers.has(link)) linkPeers.set(link, new Set());
    linkPeers.get(link).add(record);
  }

  function pointerDataX(ev) {
    const sc = state.scale;
    const rect = svg.getBoundingClientRect();
    if (!sc || !rect.width) return null;
    const px = ((ev.clientX - rect.left) / rect.width) * sc.w;
    return sc.x0 + ((px - sc.L) / sc.plotW) * (sc.x1 - sc.x0);
  }
  svg.addEventListener("pointermove", (ev) => {
    if (state.drag) {
      const x = pointerDataX(ev);
      if (x !== null) { state.drag.curX = x; render(); }
      return;
    }
    const x = pointerDataX(ev);
    if (x === null) return;
    setSnap(x);
  }, { signal });
  svg.addEventListener("pointerdown", (ev) => {
    if (ev.button !== undefined && ev.button !== 0) return;
    const x = pointerDataX(ev);
    if (x === null || !state.scale) return;
    state.drag = { startClientX: ev.clientX, startX: x, curX: x };
    try { svg.setPointerCapture(ev.pointerId); } catch { /* synthetic events may not capture */ }
  }, { signal });
  svg.addEventListener("pointerup", (ev) => {
    if (!state.drag) return;
    const drag = state.drag;
    state.drag = null;
    const movedPx = Math.abs(ev.clientX - drag.startClientX);
    if (movedPx < 4) { render(); return; }
    const a = Math.min(drag.startX, drag.curX), b = Math.max(drag.startX, drag.curX);
    if (b > a) applyRange({ x0: a, x1: b });
    else render();
  }, { signal });
  svg.addEventListener("pointercancel", () => { state.drag = null; render(); }, { signal });
  svg.addEventListener("pointerleave", () => { if (!state.drag) setSnap(null); }, { signal });
  svg.addEventListener("dblclick", () => applyRange(null), { signal });

  root.addEventListener("focus", () => {
    if (state.snapX === null) {
      const xs = allX();
      if (xs.length) setSnap(xs[Math.floor(xs.length / 2)]);
    } else updateCrosshair();
  }, { signal });
  const clearHoverOnLeave = (ev) => {
    if (ev.relatedTarget && root.contains(ev.relatedTarget)) return;
    if (state.snapX !== null) setSnap(null);
  };
  root.addEventListener("blur", clearHoverOnLeave, { signal });
  root.addEventListener("focusout", clearHoverOnLeave, { signal });
  root.addEventListener("keydown", (ev) => {
    const xs = allX();
    if (!xs.length) return;
    const idx = state.snapX === null ? -1 : xs.indexOf(state.snapX);
    const step = ev.shiftKey ? 10 : 1;
    let next = null;
    if (ev.key === "ArrowRight") next = xs[Math.min(xs.length - 1, (idx < 0 ? 0 : idx) + step)];
    else if (ev.key === "ArrowLeft") next = xs[Math.max(0, (idx < 0 ? xs.length - 1 : idx) - step)];
    else if (ev.key === "Home") next = xs[0];
    else if (ev.key === "End") next = xs[xs.length - 1];
    else if (ev.key === "PageDown") next = xs[Math.min(xs.length - 1, (idx < 0 ? 0 : idx) + 10)];
    else if (ev.key === "PageUp") next = xs[Math.max(0, (idx < 0 ? xs.length - 1 : idx) - 10)];
    else return;
    ev.preventDefault();
    setSnap(next);
  }, { signal });

  let resizeObs = null;
  let lastHostW = -1, lastHostH = -1, resizeRaf = null;
  if (typeof ResizeObserver !== "undefined") {
    // Guard against the observer loop: render() rebuilds the SVG, which can resize the
    // host and re-fire this callback in the same frame. Skip unchanged sizes and defer
    // the render to the next frame so a resize we caused does not loop.
    resizeObs = new ResizeObserver(() => {
      const hostW = host.clientWidth || 0, hostH = host.clientHeight || 0;
      if (hostW === lastHostW && hostH === lastHostH) return;
      lastHostW = hostW;
      lastHostH = hostH;
      if (resizeRaf !== null) return;
      const runResize = () => { resizeRaf = null; if (!destroyed) render(); };
      if (typeof requestAnimationFrame === "function") resizeRaf = requestAnimationFrame(runResize);
      else runResize();
    });
    resizeObs.observe(host);
  }
  const onWindowResize = () => render();
  window.addEventListener("resize", onWindowResize, { signal });
  const themeObs = typeof MutationObserver !== "undefined"
    ? new MutationObserver(() => render())
    : null;
  if (themeObs) themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  const darkMql = typeof window.matchMedia === "function" ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  const onDarkChange = () => render();
  if (darkMql) darkMql.addEventListener?.("change", onDarkChange);

  render();

  return {
    setData(series) {
      if (destroyed) return;
      state.series = normalizeSeries(series);
      const names = new Set(state.series.map((s) => s.name));
      for (const n of [...state.hiddenNames]) if (!names.has(n)) state.hiddenNames.delete(n);
      if (state.snapX !== null && !state.hoverFromLink) state.snapX = nearestSnap(state.snapX);
      render();
    },
    setRange(rng) {
      if (destroyed) return;
      applyRange(rng);
    },
    getRange() {
      // A linked chart follows link.range exactly, so an external reset to null reads back at once.
      const rng = link ? normalizeRange(link.range) : state.range;
      return rng ? { ...rng } : null;
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      controller.abort();
      resizeObs?.disconnect();
      if (resizeRaf !== null && typeof cancelAnimationFrame === "function") cancelAnimationFrame(resizeRaf);
      resizeRaf = null;
      themeObs?.disconnect();
      if (darkMql && onDarkChange) {
        try { darkMql.removeEventListener?.("change", onDarkChange); } catch { /* older impl */ }
      }
      if (link && linkPeers.has(link)) linkPeers.get(link).delete(record);
      root.remove();
    },
  };
}
export default createChart;
