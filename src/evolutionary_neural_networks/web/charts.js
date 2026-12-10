// Canvas line charts: drawing, the chart box markup, and the legend.
import { $, esc, cssVar } from "./dom.js";

export function lineChart(canvas, series, { yLabel = "", yMin = null } = {}) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const g = canvas.getContext("2d");
  g.scale(dpr, dpr);
  g.clearRect(0, 0, w, h);
  const pts = series.flatMap((s) => s.points.filter((p) => p[1] !== null && Number.isFinite(p[1])));
  const muted = cssVar("--muted"), line = cssVar("--line");
  g.font = `${cssVar("--weight-regular")} ${cssVar("--text-xs")} system-ui, sans-serif`;
  if (!pts.length) { g.fillStyle = muted; g.fillText("no data yet (scores appear at each snapshot)", 10, 20); canvas._chart = null; return; }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (yMin !== null) y0 = Math.min(y0, yMin);
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) { y1 += Math.abs(y1) * 0.1 || 1; y0 -= Math.abs(y0) * 0.1 || 0; }
  const pad = (y1 - y0) * 0.06; y1 += pad; if (yMin === null) y0 -= pad;
  const L = 48, R = 10, T = 8, B = 22;
  const X = (x) => L + ((x - x0) / (x1 - x0)) * (w - L - R);
  const Y = (y) => T + (1 - (y - y0) / (y1 - y0)) * (h - T - B);
  g.strokeStyle = line; g.lineWidth = 1; g.fillStyle = muted;
  for (let i = 0; i <= 4; i++) {
    const v = y0 + ((y1 - y0) * i) / 4, y = Y(v);
    g.beginPath(); g.moveTo(L, y); g.lineTo(w - R, y); g.stroke();
    g.textAlign = "right"; g.fillText(Math.abs(v) >= 1000 ? v.toExponential(1) : +v.toPrecision(3), L - 4, y + 3);
  }
  g.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const v = x0 + ((x1 - x0) * i) / 4;
    g.fillText(v >= 10000 ? `${+(v / 1000).toPrecision(3)}k` : Math.round(v), X(v), h - 6);
  }
  series.forEach((s) => {
    g.strokeStyle = s.color; g.lineWidth = 1.6; g.beginPath();
    let pen = false;
    for (const [x, y] of s.points) {
      if (y === null || !Number.isFinite(y)) { pen = false; continue; }
      pen ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)); pen = true;
    }
    g.stroke();
    if (s.points.length < 40) {
      g.fillStyle = s.color;
      for (const [x, y] of s.points) if (y !== null && Number.isFinite(y)) { g.beginPath(); g.arc(X(x), Y(y), 2.5, 0, 7); g.fill(); }
    }
  });
  canvas._chart = { series, X, x0, x1, L, R, w };
}
export function chartBox(title, id) {
  return `<div class="chart"><h4>${esc(title)}</h4><canvas id="${id}"></canvas><div class="legend" id="${id}-legend"></div></div>`;
}
export function drawChart(id, series, opts) {
  const c = document.getElementById(id);
  if (!c) return;
  lineChart(c, series, opts);
  $(`#${id}-legend`).innerHTML = series.map((s) => {
    const last = [...s.points].reverse().find((p) => p[1] !== null && Number.isFinite(p[1]));
    return `<span><i style="background:${s.color}"></i>${esc(s.name)}${last ? ` <b>${+last[1].toPrecision(3)}</b>` : ""}</span>`;
  }).join("");
}
