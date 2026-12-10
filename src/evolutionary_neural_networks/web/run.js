// The run view: open a run, poll its data, and hand each update to the run kind's module.
import { $, esc } from "./dom.js";
import { api } from "./api.js";
import { state, stopPolling } from "./state.js";
import { renderSidebar } from "./sidebar.js";
import { showViewer } from "./viewer.js";
import { kindOf } from "./kinds/index.js";
import { destroyCharts } from "./charts.js";

export async function openRun(name) {
  stopPolling();
  destroyCharts();
  state.view = { kind: "run", name, rows: [], lastStep: -1 };
  renderSidebar();
  $("#main").innerHTML = `<div class="empty">Loading ${esc(name)}…</div>`;
  try { await loadRun(true); } catch (e) { $("#main").innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  state.timer = setInterval(() => loadRun(false).catch(() => {}), 3000);
  const pollWorld = () => api("/api/viewer").then((v) => showViewer(v, name)).catch(() => {});
  pollWorld();
  state.worldTimer = setInterval(pollWorld, 1000);
}
export async function loadRun(first) {
  const v = state.view;
  if (!v || v.kind !== "run" || v.loading) return;
  v.loading = true;
  try { await loadRunOnce(v, first); } finally { v.loading = false; }
}
async function loadRunOnce(v, first) {
  const name = v.name, enc = encodeURIComponent(name);
  const launches = (await api(`/api/runs/${enc}`)).launches;
  if (v.launches !== undefined && launches !== v.launches) { v.rows = []; v.lastStep = -1; }  // continued: rows may rewind
  v.launches = launches;
  const [d, rows, bench, log] = await Promise.all([
    api(`/api/runs/${enc}`),
    api(`/api/runs/${enc}/metrics?since=${v.lastStep}`),
    api(`/api/runs/${enc}/bench`),
    api(`/api/runs/${enc}/log?lines=200`),
  ]);
  if (state.view !== v) return;
  if (rows.length) { v.rows.push(...rows); v.lastStep = rows[rows.length - 1].step; }
  const kind = kindOf(d.kind);
  if (first) {
    kind.renderShell(d);
    // Summary tiles sit directly under the header card (ADR 0008, section 3); each kind mounts its tiles there.
    const header = $("#main .card");
    if (header && !$("#runTiles")) {
      const tiles = document.createElement("div");
      tiles.id = "runTiles";
      header.after(tiles);
    }
  }
  return kind.update(d, v.rows, bench, log.log);
}
