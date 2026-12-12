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

import {
  ensureChartCss, normalizeRange, linkPeers,
} from "./chart_scales.js";
import { buildChartDom, render, setChartData } from "./chart_render.js";
import { wirePointer, wireKeyboard, wireWatchers, applyRange, applyHover, destroyChart } from "./chart_crosshair.js";

export function createChart(host, opts = {}) {
  if (!host) throw new Error("createChart: host element is required");
  ensureChartCss();
  const controller = new AbortController();
  const link = opts.link && typeof opts.link === "object" ? opts.link : null;
  const s = {
    host,
    opts,
    xTitle: opts.xTitle ?? "",
    yTitle: opts.yTitle ?? "",
    refLines: Array.isArray(opts.refLines) ? opts.refLines : [],
    markers: (Array.isArray(opts.markers) ? opts.markers : []).map(Number).filter(Number.isFinite),
    link,
    controller,
    signal: controller.signal,
    destroyed: false,
    state: {
      series: [],
      hiddenNames: new Set(),
      range: normalizeRange(link?.range),
      snapX: null,
      hoverFromLink: false,
      tableMode: false,
      scale: null, // { X, Y, x0, x1, y0, y1, L, R, T, B, w, h, plotW, plotH }
      drag: null, // { startClientX, startX, curX } in data coords for start/cur
    },
  };
  buildChartDom(s);
  s.record = {
    applyRange: (rng) => applyRange(s, rng, false),
    setHover: (x) => applyHover(s, x),
  };
  if (link) {
    if (!linkPeers.has(link)) linkPeers.set(link, new Set());
    linkPeers.get(link).add(s.record);
  }
  wirePointer(s);
  wireKeyboard(s);
  wireWatchers(s);
  render(s);
  return {
    setData(series) { setChartData(s, series); },
    setRange(rng) {
      if (s.destroyed) return;
      applyRange(s, rng);
    },
    getRange() {
      // A linked chart follows link.range exactly, so an external reset to null reads back at once.
      const rng = link ? normalizeRange(link?.range) : s.state.range;
      return rng ? { ...rng } : null;
    },
    destroy() { destroyChart(s); },
  };
}
export default createChart;
