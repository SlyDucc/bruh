// Chart crosshair and interaction for the SVG chart module: hover snapping and tooltip,
// linked-range broadcast, pointer drag-to-zoom, keyboard navigation, resize/theme
// watchers, and chart teardown.
import { cssVar } from "../dom.js";
import {
  el, svgEl, fmtVal, isFiniteNum, normalizeRange, linkPeers, visibleSeries, allX,
  valueAt, nearestSnap,
} from "./chart_scales.js";
import { render } from "./chart_render.js";

export function rowWithinHalfStep(s, x) {
  const { state } = s;
  const xs = allX(s);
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

export function updateCrosshair(s) {
  const { state, svg, tooltip } = s;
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
    if (!rowWithinHalfStep(s, x)) { g.hidden = true; tooltip.hidden = true; return; }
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
  for (const ser of visibleSeries(s)) {
    const v = valueAt(s, ser, x);
    if (v === null) continue;
    rows.push({ s: ser, v });
    g.appendChild(svgEl("circle", {
      cx: px, cy: sc.Y(v), r: 3.5, class: "enn-chart-cross-dot", fill: ser.color,
      stroke: cssVar("--surface") || "transparent", "stroke-width": 1,
    }));
  }
  g.hidden = false;
  if (!rows.length) { tooltip.hidden = true; return; }
  positionTooltip(s, rows, x, px, sc);
}

function positionTooltip(s, rows, x, px, sc) {
  const { tooltip, plot, svg, root, xTitle } = s;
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

export function setSnap(s, x, broadcast = true) {
  const { state, link } = s;
  const wasLinked = state.hoverFromLink;
  state.hoverFromLink = false;
  const snapped = x === null ? null : nearestSnap(s, x);
  if (snapped === state.snapX && !wasLinked) { updateCrosshair(s); return; }
  state.snapX = snapped;
  updateCrosshair(s);
  if (broadcast && link && linkPeers.has(link)) {
    for (const peer of linkPeers.get(link)) if (peer !== s.record) peer.setHover(snapped);
  }
}

export function applyRange(s, rng, broadcast = true) {
  const { state, link } = s;
  state.range = normalizeRange(rng);
  if (link) link.range = state.range ? { ...state.range } : null;
  if (state.snapX !== null && state.range && !state.hoverFromLink) {
    const snapped = nearestSnap(s, state.snapX);
    state.snapX = snapped;
  }
  render(s);
  if (broadcast && link && linkPeers.has(link)) {
    for (const peer of linkPeers.get(link)) {
      if (peer !== s.record) peer.applyRange(state.range ? { ...state.range } : null, false);
    }
  }
}

export function applyHover(s, x) {
  s.state.hoverFromLink = x !== null;
  s.state.snapX = x === null ? null : x;
  updateCrosshair(s);
}

export function pointerDataX(s, ev) {
  const { state, svg } = s;
  const sc = state.scale;
  const rect = svg.getBoundingClientRect();
  if (!sc || !rect.width) return null;
  const px = ((ev.clientX - rect.left) / rect.width) * sc.w;
  return sc.x0 + ((px - sc.L) / sc.plotW) * (sc.x1 - sc.x0);
}

function onChartPointerMove(s, ev) {
  const { state } = s;
  if (state.drag) {
    const x = pointerDataX(s, ev);
    if (x !== null) { state.drag.curX = x; render(s); }
    return;
  }
  const x = pointerDataX(s, ev);
  if (x === null) return;
  setSnap(s, x);
}

function onChartPointerDown(s, ev) {
  const { state, svg } = s;
  if (ev.button !== undefined && ev.button !== 0) return;
  const x = pointerDataX(s, ev);
  if (x === null || !state.scale) return;
  state.drag = { startClientX: ev.clientX, startX: x, curX: x };
  try { svg.setPointerCapture(ev.pointerId); } catch { /* synthetic events may not capture */ }
}

function onChartPointerUp(s, ev) {
  const { state } = s;
  if (!state.drag) return;
  const drag = state.drag;
  state.drag = null;
  const movedPx = Math.abs(ev.clientX - drag.startClientX);
  if (movedPx < 4) { render(s); return; }
  const a = Math.min(drag.startX, drag.curX), b = Math.max(drag.startX, drag.curX);
  if (b > a) applyRange(s, { x0: a, x1: b });
  else render(s);
}

export function wirePointer(s) {
  const { svg, signal } = s;
  svg.addEventListener("pointermove", (ev) => onChartPointerMove(s, ev), { signal });
  svg.addEventListener("pointerdown", (ev) => onChartPointerDown(s, ev), { signal });
  svg.addEventListener("pointerup", (ev) => onChartPointerUp(s, ev), { signal });
  svg.addEventListener("pointercancel", () => { s.state.drag = null; render(s); }, { signal });
  svg.addEventListener("pointerleave", () => { if (!s.state.drag) setSnap(s, null); }, { signal });
  svg.addEventListener("dblclick", () => applyRange(s, null), { signal });
}

function onChartFocus(s) {
  if (s.state.snapX === null) {
    const xs = allX(s);
    if (xs.length) setSnap(s, xs[Math.floor(xs.length / 2)]);
  } else updateCrosshair(s);
}

function clearHoverOnLeave(s, ev) {
  const { root } = s;
  if (ev.relatedTarget && root.contains(ev.relatedTarget)) return;
  if (s.state.snapX !== null) setSnap(s, null);
}

function onChartKeyDown(s, ev) {
  const { state } = s;
  const xs = allX(s);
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
  setSnap(s, next);
}

export function wireKeyboard(s) {
  const { root, signal } = s;
  root.addEventListener("focus", () => onChartFocus(s), { signal });
  root.addEventListener("blur", (ev) => clearHoverOnLeave(s, ev), { signal });
  root.addEventListener("focusout", (ev) => clearHoverOnLeave(s, ev), { signal });
  root.addEventListener("keydown", (ev) => onChartKeyDown(s, ev), { signal });
}

export function wireWatchers(s) {
  const { host, signal } = s;
  let lastHostW = -1, lastHostH = -1;
  s.resizeObs = null;
  s.resizeRaf = null;
  if (typeof ResizeObserver !== "undefined") {
    // Guard against the observer loop: render() rebuilds the SVG, which can resize the
    // host and re-fire this callback in the same frame. Skip unchanged sizes and defer
    // the render to the next frame so a resize we caused does not loop.
    s.resizeObs = new ResizeObserver(() => {
      const hostW = host.clientWidth || 0, hostH = host.clientHeight || 0;
      if (hostW === lastHostW && hostH === lastHostH) return;
      lastHostW = hostW;
      lastHostH = hostH;
      if (s.resizeRaf !== null) return;
      const runResize = () => { s.resizeRaf = null; if (!s.destroyed) render(s); };
      if (typeof requestAnimationFrame === "function") s.resizeRaf = requestAnimationFrame(runResize);
      else runResize();
    });
    s.resizeObs.observe(host);
  }
  s.onWindowResize = () => render(s);
  window.addEventListener("resize", s.onWindowResize, { signal });
  s.themeObs = typeof MutationObserver !== "undefined"
    ? new MutationObserver(() => render(s))
    : null;
  if (s.themeObs) s.themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  const darkMql = typeof window.matchMedia === "function" ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  s.darkMql = darkMql;
  s.onDarkChange = () => render(s);
  if (darkMql) darkMql.addEventListener?.("change", s.onDarkChange);
}

export function destroyChart(s) {
  if (s.destroyed) return;
  s.destroyed = true;
  s.controller.abort();
  s.resizeObs?.disconnect();
  const resizeRaf = s.resizeRaf;
  if (resizeRaf !== null && typeof cancelAnimationFrame === "function") cancelAnimationFrame(resizeRaf);
  s.resizeRaf = null;
  s.themeObs?.disconnect();
  if (s.darkMql && s.onDarkChange) {
    try { s.darkMql.removeEventListener?.("change", s.onDarkChange); } catch { /* older impl */ }
  }
  if (s.link && linkPeers.has(s.link)) linkPeers.get(s.link).delete(s.record);
  s.root.remove();
}
