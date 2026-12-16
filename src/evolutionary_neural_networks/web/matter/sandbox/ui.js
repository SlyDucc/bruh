// Sandbox dock UI, built with createElement/textContent only. Active
// when info.sandbox is true. Owns the shared sandbox state consumed by
// input3d.js and inspect.js.
import { attachSandboxInput } from "./input3d.js";
import { packSandboxVoxels } from "./geom3d.js";
import { createEditQueue } from "./edits.js";
import { createSandboxLive } from "./live.js";
import { applyMaterial, buildHelpCard, buildInspectorCard, buildPaletteCard, buildPlaneCard,
  buildSimulationCard, buildToolsCard, buildVisibilityCard, setTool, syncBrush, syncEyes,
  syncPlane, syncTools } from "./cards.js";

function _initialState(info, shellEl) {
  const palette = info.palette || { names: [], colors: [], states: [], empty: [] };
  const [sizeX, sizeY, sizeZ] = info.shape || [0, 0, 0];
  let firstMat = 0;
  while (firstMat < palette.names.length && palette.empty[firstMat]) firstMat += 1;
  return {
    tool: "attach", materialId: firstMat, brushRadius: 0, brushShape: "cube", tempValue: 850, chargeValue: 0,
    agentKind: (info.agent_kinds || [])[0] || "random", facing: 0,
    cutX: sizeX - 1, cutY: sizeY - 1, cutZ: sizeZ - 1,
    showShell: Boolean(shellEl && shellEl.checked), hiddenMaterials: new Set(),
    planeAxis: 1, planeIndex: sizeY > 1 ? 1 : 0, workPlaneOn: true, visionCells: null, visionAim: null,
  };
}

function buildDock(u, root) {
  const nav = document.createElement("div");
  nav.className = "dock-nav";
  nav.setAttribute("role", "group");
  nav.setAttribute("aria-label", "Sandbox panels");
  root.appendChild(nav);
  const panels = new Map();
  u.openPanel = (name) => {
    for (const [key, { button, panel }] of panels) {
      button.setAttribute("aria-pressed", String(key === name));
      panel.hidden = key !== name;
    }
  };
  for (const name of ["Edit", "View", "Physics", "Metrics", "Help"]) {
    const button = document.createElement("button");
    button.textContent = name;
    const panel = document.createElement("div");
    panel.className = "dock-page";
    panels.set(name, { button, panel });
    button.addEventListener("click", () => u.openPanel(name));
    nav.appendChild(button);
    root.appendChild(panel);
  }
  u.root = panels.get("Edit").panel;
  buildToolsCard(u);
  buildInspectorCard(u);
  buildPlaneCard(u);
  buildPaletteCard(u);
  u.root = panels.get("View").panel;
  buildVisibilityCard(u);
  u.root.appendChild(root.querySelector(".sb-refs"));
  u.root = panels.get("Physics").panel;
  const ticks = u.ctx.playbarEl.querySelector(".sb-ticks");
  if (ticks) u.root.appendChild(ticks);
  buildSimulationCard(u);
  // The cell, world, and agent cards move into the dock, so they show next to the 3D view.
  const side = document.querySelector("aside");
  panels.get("Metrics").panel.append(...side.querySelectorAll('[data-page="inspect"], [data-page="metrics"]'));
  side.hidden = true;
  u.root = panels.get("Help").panel;
  buildHelpCard(u);
  u.openPanel("Edit");
}

export function initSandbox(ctx) {
  const info = ctx.info, view3d = ctx.view3d;
  const shellEl = document.getElementById("show-shell");
  const state = _initialState(info, shellEl);
  const u = { ctx, info, state, shellEl, root: null, input: null, inspector: null,
    palette: info.palette || { names: [], colors: [], states: [], empty: [] },
    stateNames: info.state_names || ["solid", "powder", "liquid", "gas"],
    sizeX: (info.shape || [0, 0, 0])[0], sizeY: (info.shape || [0, 0, 0])[1], sizeZ: (info.shape || [0, 0, 0])[2],
    toolButtons: new Map(), axisButtons: new Map(), matRows: [], cutControls: [] };
  const refreshGhost = () => { if (u.input) u.input.refreshGhost(); };
  const root = document.getElementById("sandbox-dock");
  if (!root) return { state, refreshGhost, setTool() {}, focusSearch() {}, setMaterial() {},
    flushEdits: async () => {}, dropPendingEdits() {}, onStatus() {}, onSnapshot() {} };
  u.root = root;
  root.hidden = false;
  root.setAttribute("role", "region"); root.setAttribute("aria-label", "Sandbox controls");
  document.body.classList.add("sandbox-mode");
  let sandboxLive = null;
  const editQueue = createEditQueue((edit) => ctx.post({ action: "edit", edit }), {
    getEpoch: () => ctx.getStatus?.()?.epoch,
    onChange: () => sandboxLive?.onChange(),
    onBatchCommitted: (ms, edits) => sandboxLive?.onBatchCommitted(ms, edits) });
  u.editQueue = editQueue;
  sandboxLive = createSandboxLive({ info, view3d, post: ctx.post, getStatus: ctx.getStatus,
    getSnap: ctx.getSnap, perf: ctx.perf, playbarEl: ctx.playbarEl, editQueue });
  buildDock(u, root);
  const focusSearch = () => {
    u.openPanel("Edit");
    u.searchInput.focus();
    u.searchInput.select();
  };
  if (view3d && typeof view3d.setSandbox === "function") view3d.setSandbox(packSandboxVoxels);
  u.input = attachSandboxInput(sandboxLive.view3d, {
    state,
    info: () => info,
    snap: () => ctx.getSnap(),
    selected: () => ctx.getSelected(),
    postEdit: (edit) => editQueue.push(edit),
    postControl: (cmd) => ctx.post(cmd),
    onInspect: (cell) => u.inspector.inspectCell(cell.x, cell.y, cell.z),
    onPickMaterial: (id) => applyMaterial(u, id),
    onSelect: (x, y, z) => ctx.onSelect(x, y, z),
    onToolChange: () => {
      u.openPanel("Edit");
      syncTools(u);
      u.toolButtons.get(u.state.tool).closest(".dock-page").scrollTop = 0;
    },
    onPlaneChange: () => syncPlane(u),
    onBrushChange: () => syncBrush(u),
    focusSearch,
    togglePause: () => ctx.togglePause(),
  });
  syncTools(u); syncBrush(u); syncPlane(u); syncEyes(u); applyMaterial(u, state.materialId);
  return { state, inspector: u.inspector, setTool: (name) => setTool(u, name),
    setMaterial: (id) => applyMaterial(u, id), refreshGhost: () => refreshGhost(), flushEdits: editQueue.flush,
    dropPendingEdits: editQueue.dropPending, onStatus: sandboxLive.onStatus, onSnapshot: sandboxLive.onSnapshot,
    focusSearch };
}
