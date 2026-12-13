// Sandbox dock UI, built with createElement/textContent only. Active
// when info.sandbox is true. Owns the shared sandbox state consumed by
// sandbox_input3d.js and sandbox_inspect.js.
import { attachSandboxInput } from "./sandbox_input3d.js";
import { packSandboxVoxels } from "./sandbox_geom3d.js";
import { createEditQueue } from "./sandbox_edits.js";
import { createSandboxLive } from "./sandbox_live.js";
import { applyMaterial, buildHelpCard, buildInspectorCard, buildPaletteCard, buildPlaneCard,
  buildSimulationCard, buildToolsCard, buildVisibilityCard, setTool, syncBrush, syncEyes,
  syncPlane, syncTools } from "./sandbox_ui_cards.js";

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
  buildToolsCard(u);
  buildPlaneCard(u);
  buildPaletteCard(u);
  buildVisibilityCard(u);
  buildSimulationCard(u);
  buildInspectorCard(u);
  buildHelpCard(u);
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
    onToolChange: () => syncTools(u),
    onPlaneChange: () => syncPlane(u),
    onBrushChange: () => syncBrush(u),
    focusSearch: () => { u.searchInput.focus(); u.searchInput.select(); },
    togglePause: () => ctx.togglePause(),
  });
  syncTools(u); syncBrush(u); syncPlane(u); syncEyes(u); applyMaterial(u, state.materialId);
  return { state, inspector: u.inspector, setTool: (name) => setTool(u, name),
    setMaterial: (id) => applyMaterial(u, id), refreshGhost: () => refreshGhost(), flushEdits: editQueue.flush,
    dropPendingEdits: editQueue.dropPending, onStatus: sandboxLive.onStatus, onSnapshot: sandboxLive.onSnapshot,
    focusSearch: () => { u.searchInput.focus(); u.searchInput.select(); } };
}
