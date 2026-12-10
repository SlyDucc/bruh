// Chart adapter (ADR 0008, section 4): the chart box markup and a registry that
// mounts one SVG chart per host element. All drawing lives in web/chart/
// (createChart from the parallel chart module); this file only translates the
// run and compare views' data shape into that module's API:
//   createChart(host, {xTitle, yTitle, refLines, markers, link, yMin, yMax})
//   chart.setData(series)   // a bare series array, not an object
//   series = [{name, color, points, bandPoints: [[x, lo, hi], ...]}]
// Views pass {series, refLines, verticalLines, bands} plus opts {link, xLabel,
// yLabel, yMin}. A series band as {lower, upper} point lists becomes bandPoints;
// verticalLines become vertical reference lines; a series with markers: true
// marks every finite point (validation checks), markers: [x, ...] marks those x.
// The chart module reads refLines and markers only at creation, so when they
// change (a new best generation, a new validation check) the chart is recreated;
// the shared link object carries the zoom range across the recreation. Live
// updates otherwise call setData only. No canvas is used anywhere here.
import { esc } from "./dom.js";
import { createChart } from "./chart/chart.js";

export function createChartLink() {
  // The chart module links charts that share one plain object; it keeps the
  // peer set in a WeakMap, so an empty object is the whole link state needed
  // (the module itself writes the shared zoom range onto it).
  return {};
}

export function chartBox(title, id) {
  return `<div class="chart" data-chart-box="${esc(id)}"><h4>${esc(title)}</h4>` +
    `<div class="chart-host" id="${esc(id)}"></div></div>`;
}

const registry = new Map(); // host id -> {host, chart, sig}

function finiteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function bandPointsFrom(band) {
  if (!band) return [];
  if (Array.isArray(band)) {
    return band
      .map((p) => [Number(p?.[0]), Number(p?.[1]), Number(p?.[2])])
      .filter((p) => p.every(Number.isFinite))
      .sort((a, b) => a[0] - b[0]);
  }
  const lo = band.lower || band.lo;
  const hi = band.upper || band.hi;
  if (!Array.isArray(lo) || !Array.isArray(hi)) return [];
  const loByX = new Map(lo.map((p) => [Number(p?.[0]), Number(p?.[1])]));
  return hi
    .map((p) => [Number(p?.[0]), loByX.get(Number(p?.[0])), Number(p?.[1])])
    .filter((p) => p.every(Number.isFinite))
    .sort((a, b) => a[0] - b[0]);
}

function normalizeSeries(src) {
  const series = (src.series || []).map((s) => {
    const out = { ...s, points: s.points || [], bandPoints: bandPointsFrom(s.bandPoints || s.band) };
    delete out.band;
    return out;
  });
  // Top-level bands ({name, color, lower, upper}) attach to the series they
  // name ("<series> band") or whose color they carry; leftovers go to series 0.
  for (const b of src.bands || []) {
    const pts = bandPointsFrom(b);
    if (!pts.length || !series.length) continue;
    const base = String(b.name || "").replace(/ band$/, "");
    const target = series.find((s) => s.name === base)
      || series.find((s) => b.color && s.color === b.color) || series[0];
    target.bandPoints = [...(target.bandPoints || []), ...pts].sort((a, c) => a[0] - c[0]);
  }
  return series;
}

function refLinesFrom(src) {
  const horizontal = src.refLines || src.references || src.refs || [];
  const out = horizontal
    .filter((r) => r && finiteNum(Number(r.value)))
    .map((r) => ({ value: Number(r.value), label: r.label, orientation: r.orientation || r.axis }));
  const vertical = src.verticalLines || src.vLines || [];
  for (const v of vertical) {
    if (typeof v === "number" && Number.isFinite(v)) out.push({ value: v, orientation: "vertical" });
    else if (v && finiteNum(Number(v.x ?? v.value))) {
      out.push({ value: Number(v.x ?? v.value), label: v.label, orientation: "vertical" });
    }
  }
  // An object-shaped data.markers list is the old fallback's vertical lines.
  if (Array.isArray(src.markers)) {
    for (const m of src.markers) {
      if (m && typeof m === "object" && finiteNum(Number(m.x ?? m.value))) {
        out.push({ value: Number(m.x ?? m.value), label: m.label, orientation: "vertical" });
      }
    }
  }
  return out;
}

function markerXsFrom(series, src, opts) {
  const xs = new Set();
  const addList = (list) => {
    if (Array.isArray(list)) for (const v of list) if (finiteNum(Number(v))) xs.add(Number(v));
  };
  addList(opts.markers);
  if (Array.isArray(src.markers)) addList(src.markers);
  addList(src.markerXs);
  for (const s of series) {
    if (s.markers === true) {
      for (const p of s.points || []) {
        if (finiteNum(Number(p?.[0])) && finiteNum(Number(p?.[1]))) xs.add(Number(p[0]));
      }
    } else if (Array.isArray(s.markers)) addList(s.markers);
  }
  return [...xs].sort((a, b) => a - b);
}

export function setChartData(id, data, opts = {}) {
  const host = document.getElementById(id);
  if (!host) return null;
  const src = Array.isArray(data) ? { series: data } : (data || {});
  const series = normalizeSeries(src);
  const refLines = refLinesFrom(src);
  const markers = markerXsFrom(series, src, opts);
  const xTitle = opts.xTitle ?? opts.xLabel ?? "";
  const yTitle = opts.yTitle ?? opts.yLabel ?? opts.title ?? "";
  const link = opts.link && typeof opts.link === "object" ? opts.link : null;
  // Titles and limits are creation-time options too (the compare food chart
  // changes its y title with the raw/relative toggle), so they join the sig.
  const sig = JSON.stringify({ refLines, markers, xTitle, yTitle,
    yMin: opts.yMin ?? null, yMax: opts.yMax ?? null, height: opts.height ?? null,
    emptyText: opts.emptyText ?? null });
  let rec = registry.get(id);
  if (!rec || rec.host !== host || rec.sig !== sig || rec.link !== link) {
    const prevRange = rec?.chart?.getRange?.() || null;
    rec?.chart?.destroy?.();
    if (link && prevRange && !link.range) link.range = prevRange;
    rec = {
      host,
      sig,
      link,
      chart: createChart(host, {
        xTitle,
        yTitle,
        refLines,
        markers,
        link,
        yMin: opts.yMin,
        yMax: opts.yMax,
        height: opts.height,
        emptyText: opts.emptyText,
      }),
    };
    registry.set(id, rec);
  }
  rec.chart.setData(series);
  return rec.chart;
}

export function destroyChart(id) {
  const rec = registry.get(id);
  if (rec) { rec.chart?.destroy?.(); registry.delete(id); }
}

export function destroyCharts() {
  for (const rec of registry.values()) rec.chart?.destroy?.();
  registry.clear();
}
