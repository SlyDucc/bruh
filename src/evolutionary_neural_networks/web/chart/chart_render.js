// Chart rendering for the SVG chart module: builds the chart DOM and draws the axes,
// bands, series lines, markers, reference lines, legend, and data table into it.
import { cssVar } from "../dom.js";
import {
  BAND_OPACITY, MARKER_RADIUS, el, svgEl, fmtTick, fmtVal, niceTicks, isFiniteNum,
  normalizeRange, normalizeSeries, rangesEqual, visibleSeries, effectiveDomain, bandColorFor, niceCeil, niceFloor,
} from "./chart_scales.js";
import { updateCrosshair } from "./chart_crosshair.js";

export function buildChartDom(s) {
  const { host, xTitle, yTitle } = s;
  s.root = el("div", "enn-chart");
  s.root.tabIndex = 0;
  s.root.setAttribute("aria-label", [yTitle, xTitle].filter(Boolean).join(", ") || "Chart");
  s.toolbar = el("div", "enn-chart-toolbar");
  s.legend = el("div", "enn-chart-legend");
  s.tableBtn = el("button", "enn-chart-table-btn", "Table");
  s.tableBtn.type = "button";
  s.tableBtn.setAttribute("aria-pressed", "false");
  s.toolbar.append(s.legend, s.tableBtn);
  s.plot = el("div", "enn-chart-plot");
  s.svg = svgEl("svg", { class: "enn-chart-svg", role: "img" });
  s.tooltip = el("div", "enn-chart-tooltip");
  s.tooltip.setAttribute("role", "tooltip");
  s.tooltip.hidden = true;
  s.tableWrap = el("div", "enn-chart-table-wrap");
  s.tableWrap.hidden = true;
  s.plot.append(s.svg, s.tooltip, s.tableWrap);
  s.root.append(s.toolbar, s.plot);
  host.appendChild(s.root);
  s.tableBtn.addEventListener("click", () => setTableMode(s, !s.state.tableMode), { signal: s.signal });
}
function renderEmpty(s, w, L, R, T, B) {
  const { state, svg, tooltip, opts } = s;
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
  renderLegend(s);
  if (state.tableMode) renderTable(s);
}

function computeScale(s, w, L, R, T, B, h) {
  const { state, opts, refLines } = s;
  const plotW = w - L - R, plotH = h - T - B;
  let { x0, x1 } = effectiveDomain(s);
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
  for (const ser of visibleSeries(s)) {
    for (const [x, y] of ser.points) consider(x, y);
    for (const [x, lo, hi] of ser.bandPoints) { consider(x, lo); consider(x, hi); }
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
  return { X, Y, x0, x1, y0, y1, L, R, T, B, w, h, plotW, plotH, forcedTick };
}

function drawGrid(s, sc, cols) {
  const { svg } = s;
  const { X, Y, L, T, plotW, plotH, forcedTick } = sc;
  const { lineCol, strongCol, mutedCol } = cols;
  const xTicks = forcedTick !== null ? { ticks: [forcedTick], step: 1 } : niceTicks(sc.x0, sc.x1, 5);
  const yTicks = niceTicks(sc.y0, sc.y1, 4);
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
}

function drawBands(s, sc) {
  const { svg } = s;
  const { X, Y, x0, x1 } = sc;
  // Bands first so lines draw on top.
  for (const ser of visibleSeries(s)) {
    if (!ser.bandPoints.length) continue;
    const pts = ser.bandPoints.filter(([x]) => x >= x0 && x <= x1);
    if (pts.length < 2) continue;
    const fwd = pts.map(([x, , hi]) => `${X(x).toFixed(1)},${Y(hi).toFixed(1)}`).join(" ");
    const rev = [...pts].reverse().map(([x, lo]) => `${X(x).toFixed(1)},${Y(lo).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("polygon", {
      points: `${fwd} ${rev}`, class: "enn-chart-band", fill: bandColorFor(s, ser),
      "fill-opacity": BAND_OPACITY, stroke: "none",
    }));
  }
}

function drawLines(s, sc) {
  const { svg } = s;
  const { X, Y, x0, x1 } = sc;
  // Series lines in reverse legend order (first legend entry ends on top), broken at
  // non-finite values. A series with over 150 points in view thins to 1.25 px.
  for (const ser of [...visibleSeries(s)].reverse()) {
    let d = "", pen = false, inView = 0;
    for (const [x, y] of ser.points) {
      if (!isFiniteNum(y) || x < x0 || x > x1) { pen = false; continue; }
      inView++;
      d += `${pen ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`;
      pen = true;
    }
    if (d) {
      const strokeWidth = isFiniteNum(ser.width) ? ser.width : (inView > 150 ? 1.25 : 2);
      svg.appendChild(svgEl("path", {
        d, class: "enn-chart-line", fill: "none", stroke: ser.color, "stroke-width": strokeWidth,
        "stroke-linejoin": "round", "stroke-linecap": "round",
      }));
    }
  }
}

function drawMarkers(s, sc, cols) {
  const { svg, markers } = s;
  const { X, Y, x0, x1 } = sc;
  const { surfaceCol } = cols;
  // Markers: 8 px circles only at opts.markers x positions with an exact point.
  for (const ser of visibleSeries(s)) {
    const byX = new Map(ser.points.filter((p) => isFiniteNum(p[1])).map((p) => [p[0], p[1]]));
    for (const mx of markers) {
      if (!byX.has(mx) || mx < x0 || mx > x1) continue;
      svg.appendChild(svgEl("circle", {
        cx: X(mx), cy: Y(byX.get(mx)), r: MARKER_RADIUS, class: "enn-chart-marker",
        fill: ser.color, stroke: surfaceCol, "stroke-width": 1,
      }));
    }
  }
}

function drawRefLines(s, sc, cols) {
  const { svg, refLines } = s;
  const { X, Y, x0, x1, L, T, plotW, plotH } = sc;
  const { strongCol, mutedCol } = cols;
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
}

function drawAxisTitles(s, sc, cols) {
  const { svg, xTitle, yTitle } = s;
  const { T, B, L, plotW, plotH, h } = sc;
  const { textCol } = cols;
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
}

export function render(s) {
  const { host, root, svg, tooltip, state, link, opts, xTitle } = s;
  if (s.destroyed) return;
  // External writers may assign link.range directly (including null to reset); adopt it on the next render.
  if (link && !rangesEqual(state.range, normalizeRange(link.range))) {
    state.range = normalizeRange(link.range);
  }
  const w = Math.max(280, Math.round(host.clientWidth || root.clientWidth || 640));
  const L = 58, R = 14, T = 18, B = xTitle ? 46 : 32;
  const hasPoints = visibleSeries(s).some((ser) => ser.points.some((p) => isFiniteNum(p[1]))
    || ser.bandPoints.length);
  if (!hasPoints) {
    // Empty chart: no axes or grid, one muted line in a 120 px plot area.
    renderEmpty(s, w, L, R, T, B);
    return;
  }
  const h = Math.max(160, Math.round(Number(opts.height) || 240));
  const plotW = w - L - R, plotH = h - T - B;
  const sc = computeScale(s, w, L, R, T, B, h);
  const { X, Y, x0, x1, y0, y1, forcedTick } = sc;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.removeAttribute("width");
  svg.removeAttribute("height");
  svg.hidden = state.tableMode;
  svg.replaceChildren();
  const cols = {
    lineCol: cssVar("--line") || "currentColor",
    strongCol: cssVar("--line-strong") || cssVar("--line") || "currentColor",
    mutedCol: cssVar("--muted") || "currentColor",
    textCol: cssVar("--text") || "currentColor",
    surfaceCol: cssVar("--surface") || "transparent",
  };
  drawGrid(s, sc, cols);
  drawBands(s, sc);
  drawLines(s, sc);
  drawMarkers(s, sc, cols);
  drawRefLines(s, sc, cols);
  drawAxisTitles(s, sc, cols);
  // Crosshair group, rebuilt by updateCrosshair().
  const g = svgEl("g", { class: "enn-chart-crosshair" });
  g.hidden = true;
  svg.appendChild(g);
  if (state.drag) drawDragRect(s);
  renderLegend(s);
  if (state.tableMode) renderTable(s);
  updateCrosshair(s);
}

export function drawDragRect(s) {
  const { state, svg } = s;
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

export function renderLegend(s) {
  const { state, legend, signal } = s;
  legend.replaceChildren();
  if (state.series.length < 2) return;
  for (const ser of state.series) {
    const hiddenS = state.hiddenNames.has(ser.name);
    const btn = el("button", "enn-chart-legend-item" + (hiddenS ? " is-hidden" : ""));
    btn.type = "button";
    btn.setAttribute("aria-pressed", String(!hiddenS));
    const key = el("span", "enn-chart-legend-key");
    if (!hiddenS) {
      key.style.borderTopColor = ser.color;
      key.style.background = ser.color;
    }
    const label = el("span", "enn-chart-legend-label", ser.name);
    btn.append(key, label);
    btn.addEventListener("click", () => {
      if (state.hiddenNames.has(ser.name)) state.hiddenNames.delete(s.name);
      else state.hiddenNames.add(ser.name);
      if (state.snapX !== null && !state.hoverFromLink) state.snapX = nearestSnap(s, state.snapX);
      render(s);
    }, { signal });
    legend.appendChild(btn);
  }
}

export function renderTable(s) {
  const { state, tableWrap, xTitle } = s;
  const { x0, x1 } = effectiveDomain(s);
  const cols = visibleSeries(s);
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

export function setTableMode(s, on) {
  const { state, tableBtn, tableWrap, svg, tooltip } = s;
  state.tableMode = on;
  tableBtn.textContent = on ? "Chart" : "Table";
  tableBtn.setAttribute("aria-pressed", String(on));
  tableWrap.hidden = !on;
  svg.hidden = on;
  if (on) {
    tooltip.hidden = true;
    const g = svg.querySelector(".enn-chart-crosshair");
    if (g) g.hidden = true;
    renderTable(s);
  } else updateCrosshair(s);
}

export function setChartData(s, series) {
  if (s.destroyed) return;
  s.state.series = normalizeSeries(series);
  const names = new Set(s.state.series.map((ser) => ser.name));
  for (const n of [...s.state.hiddenNames]) if (!names.has(n)) s.state.hiddenNames.delete(n);
  if (s.state.snapX !== null && !s.state.hoverFromLink) s.state.snapX = nearestSnap(s, s.state.snapX);
  render(s);
}

