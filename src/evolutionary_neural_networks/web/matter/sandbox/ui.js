// Sandbox dock UI, built with createElement/textContent only. Active
// when info.sandbox is true. Owns the shared sandbox state consumed by
// input3d.js and inspect.js.
import { attachSandboxInput } from "./input3d.js";
import { packSandboxVoxels } from "./geom3d.js";
import { createEditQueue } from "./edits.js";
import { createSandboxLive } from "./live.js";
import { applyMaterial, buildHelpCard, buildInspectorCard, buildPaletteCard, buildPlaneCard,
  buildSimulationCard, buildToolsCard, buildVisibilityCard, setTool, syncBrush, syncEyes,
  syncPasses, syncPlane, syncTools } from "./cards.js";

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

// Fill the edit pages of the dock. The dock and its other pages come from dock.js and the page markup.
function buildDock(u, dock) {
  u.openPanel = dock.open;
  u.root = dock.page("Edit");
  buildToolsCard(u);
  buildInspectorCard(u);
  buildPlaneCard(u);
  buildPaletteCard(u);
  u.root = dock.page("View");
  buildVisibilityCard(u);
  u.root.appendChild(document.querySelector(".sb-refs"));
  u.root = dock.page("Physics");
  const ticks = u.ctx.playbarEl.querySelector(".sb-ticks");
  if (ticks) u.root.appendChild(ticks);
  buildSimulationCard(u);
  u.root = dock.page("Help");
  buildHelpCard(u);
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
  let sandboxLive = null;
  const editQueue = createEditQueue((edit) => ctx.post({ action: "edit", edit }), {
    getEpoch: () => ctx.getStatus?.()?.epoch,
    onChange: () => sandboxLive?.onChange(),
    onBatchCommitted: (ms, edits) => sandboxLive?.onBatchCommitted(ms, edits) });
  u.editQueue = editQueue;
  sandboxLive = createSandboxLive({ info, view3d, post: ctx.post, getStatus: ctx.getStatus,
    getSnap: ctx.getSnap, perf: ctx.perf, playbarEl: ctx.playbarEl, editQueue });
  buildDock(u, ctx.dock);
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
    postEdit: (edit, stroke) => editQueue.push(edit, stroke),
    postControl: (cmd) => ctx.post(cmd),
    onInspect: (hit) => {
      u.inspector.inspectCell(hit.x, hit.y, hit.z);
      if (hit.slot === undefined) u.inspector.clearAgent();
      else u.inspector.inspectAgent(hit.slot);
    },
    onPickMaterial: (id) => applyMaterial(u, id),
    onSelect: (hit) => ctx.onSelect(hit),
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
    dropPendingEdits: editQueue.dropPending, focusSearch,
    onSnapshot: () => { sandboxLive.onSnapshot(); u.inspector.refresh(); },
    onStatus: (status) => { syncPasses(u, status); return sandboxLive.onStatus(status); } };
}
