// The sidebar lists (experiments and runs), their click handling, the GPU readout, and the periodic refresh.
import { $, esc, fmtNum, toast } from "./dom.js";
import { api } from "./api.js";
import { state } from "./state.js";
import { go } from "./router.js";
import { kindOf } from "./kinds/index.js";
import { openEsStartForm } from "./editor.js";

export function renderSidebar() {
  const v = state.view || {};
  $("#expList").innerHTML = state.experiments.map((e) => `
    <div class="item ${v.kind === "exp" && v.name === e.name ? "sel" : ""}" data-exp="${esc(e.name)}">
      <div class="main"><div class="title">${esc(e.name)}</div>
      <div class="sub">${esc(e.description || "")}</div></div></div>`).join("") || `<div class="item sub muted">None yet</div>`;
  $("#runList").innerHTML = state.runs.map((r) => {
    const kind = kindOf(r.kind);
    const shown = kind.sidebarScore(r);
    const brains = (r.brain_types || []).join(", ");
    return `<div class="item ${v.kind === "run" && v.name === r.name ? "sel" : ""}" data-run="${esc(r.name)}"${brains ? ` title="${esc(brains)}"` : ""}>
      <input type="checkbox" data-cmp="${esc(r.name)}" ${state.compare.has(r.name) ? "checked" : ""} title="Compare" style="margin-top:4px">
      <span class="dot ${esc(r.status)}" title="${esc(r.status)}"></span>
      <div class="main"><div class="title"><span class="run-name">${esc(r.name)}</span>${shown ? `<span class="item-score">${esc(shown)}</span>` : ""}</div>
      <div class="sub">${esc(r.status)} · ${kind.sidebarProgress(r)}</div></div></div>`;
  }).join("") || `<div class="item sub muted">No runs yet</div>`;
}
document.addEventListener("click", (ev) => {
  const cmp = ev.target.closest("[data-cmp]");
  if (cmp) {
    cmp.checked ? state.compare.add(cmp.dataset.cmp) : state.compare.delete(cmp.dataset.cmp);
    ev.stopPropagation(); return;
  }
  const exp = ev.target.closest("[data-exp]");
  if (exp) return go("experiment", exp.dataset.exp);
  const run = ev.target.closest("[data-run]");
  if (run) return go("run", run.dataset.run);
});
$("#newExp").onclick = () => go("editor", { name: "", description: "", options: {} }, null);
$("#newEsBtn").onclick = async () => { try { await openEsStartForm(); } catch (e) { toast(e.message, true); } };
$("#compareBtn").onclick = () => {
  if (state.compare.size < 1) return toast("Check the runs to compare first");
  go("compare", [...state.compare]);
};

export async function refreshLists() {
  try {
    [state.experiments, state.runs] = await Promise.all([api("/api/experiments"), api("/api/runs")]);
    renderSidebar();
  } catch (e) { toast(`Cannot reach the dashboard server: ${e.message}`, true); }
}
export async function refreshGpu() {
  try {
    const g = await api("/api/gpu");
    $("#gpu").textContent = g ? `${g.name} · ${fmtNum(g.memory_used_mb)} / ${fmtNum(g.memory_total_mb)} MB · ${g.utilization}% busy` : "";
  } catch { /* the header just stays empty */ }
}
