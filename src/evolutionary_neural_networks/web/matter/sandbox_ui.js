// Sandbox dock UI, built with createElement/textContent only. Active
// when info.sandbox is true. Owns the shared sandbox state consumed by
// sandbox_input3d.js and sandbox_inspect.js.
import { attachSandboxInput } from "./sandbox_input3d.js";
import { createInspector } from "./sandbox_inspect.js";
import { packSandboxVoxels } from "./sandbox_geom3d.js";
import { createEditQueue } from "./sandbox_edits.js";
import { createSandboxLive } from "./sandbox_live.js";

function makeEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const STATE_NUM = { solid: 0, powder: 1, liquid: 2, gas: 3 };
const TOOLS = [["attach", "Attach"], ["erase", "Erase"], ["box", "Box"], ["heat", "Heat/Cool"],
  ["charge", "Charge"], ["inspect", "Inspect"], ["spawn", "Spawn Agent"]];
const AXIS_NAMES = ["X", "Y", "Z"];

export function initSandbox(ctx) {
  const info = ctx.info, view3d = ctx.view3d;
  const palette = info.palette || { names: [], colors: [], states: [], empty: [] };
  const stateNames = info.state_names || ["solid", "powder", "liquid", "gas"];
  const [sizeX, sizeY, sizeZ] = info.shape || [0, 0, 0];
  let firstMat = 0;
  while (firstMat < palette.names.length && palette.empty[firstMat]) firstMat += 1;
  const shellEl = document.getElementById("show-shell");
  const state = {
    tool: "attach", materialId: firstMat, brushRadius: 0, brushShape: "cube", tempValue: 850, chargeValue: 0,
    agentKind: (info.agent_kinds || [])[0] || "random", facing: 0,
    cutX: sizeX - 1, cutY: sizeY - 1, cutZ: sizeZ - 1,
    showShell: Boolean(shellEl && shellEl.checked), hiddenMaterials: new Set(),
    planeAxis: 1, planeIndex: sizeY > 1 ? 1 : 0, workPlaneOn: true, visionCells: null, visionAim: null,
  };
  let input = null;
  const refreshGhost = () => { if (input) input.refreshGhost(); };
  const root = document.getElementById("sandbox-dock");
  if (!root) return { state, refreshGhost, setTool() {}, focusSearch() {}, setMaterial() {},
    flushEdits: async () => {}, dropPendingEdits() {}, onStatus() {}, onSnapshot() {} };
  root.hidden = false;
  root.setAttribute("role", "region"); root.setAttribute("aria-label", "Sandbox controls");
  document.body.classList.add("sandbox-mode");
  let sandboxLive = null;
  const editQueue = createEditQueue((edit) => ctx.post({ action: "edit", edit }), {
    getEpoch: () => ctx.getStatus?.()?.epoch,
    onChange: () => sandboxLive?.onChange(),
    onBatchCommitted: (ms, edits) => sandboxLive?.onBatchCommitted(ms, edits) });
  sandboxLive = createSandboxLive({ info, view3d, post: ctx.post, getStatus: ctx.getStatus,
    getSnap: ctx.getSnap, perf: ctx.perf, playbarEl: ctx.playbarEl, editQueue });

  function card(title) {
    const c = makeEl("section", "sb-card"); c.appendChild(makeEl("h2", "", title));
    root.appendChild(c); return c;
  }
  function row(parent) { const r = makeEl("div", "sb-row"); parent.appendChild(r); return r; }
  function button(parent, text, fn, className) {
    const b = makeEl("button", className || "", text); b.type = "button";
    b.addEventListener("click", fn); parent.appendChild(b); return b;
  }
  function numberInput(parent, value, min, max, label) {
    const el = document.createElement("input"); el.type = "number";
    if (label) el.setAttribute("aria-label", label);
    el.value = String(value); el.min = String(min); el.max = String(max); el.step = "1";
    parent.appendChild(el); return el;
  }

  const toolsCard = card("Tools");
  const toolRow = row(toolsCard);
  const toolButtons = new Map();
  for (const [name, label] of TOOLS) {
    const b = button(toolRow, label, () => setTool(name), "sb-tool"); toolButtons.set(name, b);
  }
  const brushRow = row(toolsCard);
  const shapeBtn = button(brushRow, "Brush: cube", () => {
    state.brushShape = state.brushShape === "sphere" ? "cube" : "sphere"; syncBrush(); refreshGhost();
  });
  const radiusInput = document.createElement("input");
  radiusInput.type = "range"; radiusInput.min = "0"; radiusInput.max = "8"; radiusInput.value = "0";
  radiusInput.setAttribute("aria-label", "Brush radius");
  brushRow.appendChild(makeEl("label", "", "Radius "));
  brushRow.appendChild(radiusInput);
  const radiusOut = makeEl("span", "nums", "r=0");
  brushRow.appendChild(radiusOut);
  radiusInput.addEventListener("input", () => {
    state.brushRadius = Number(radiusInput.value) || 0; syncBrush(); refreshGhost();
  });
  const matRow = row(toolsCard);
  const matSwatch = makeEl("span", "sb-swatch");
  const matName = makeEl("span", "", "");
  matRow.appendChild(makeEl("label", "", "Material "));
  matRow.appendChild(matSwatch); matRow.appendChild(matName);
  const heatRow = row(toolsCard);
  heatRow.appendChild(makeEl("label", "", "Temp °C "));
  const tempInput = numberInput(heatRow, state.tempValue, -200, 2000, "Temperature (Celsius)");
  tempInput.addEventListener("change", () => { state.tempValue = Number(tempInput.value) || 0; });
  for (const preset of [-20, 20, 850]) button(heatRow, `${preset}°C`, () => {
    tempInput.value = String(preset); state.tempValue = preset; });
  heatRow.appendChild(makeEl("label", "", "Charge "));
  const chargeInput = numberInput(heatRow, 0, -127, 127, "Charge");
  chargeInput.addEventListener("change", () => { state.chargeValue = Number(chargeInput.value) || 0; });
  const agentRow = row(toolsCard);
  agentRow.appendChild(makeEl("label", "", "Agent "));
  const kindSelect = document.createElement("select"); kindSelect.setAttribute("aria-label", "Agent kind");
  for (const kind of info.agent_kinds || []) kindSelect.appendChild(new Option(kind, kind));
  kindSelect.addEventListener("change", () => { state.agentKind = kindSelect.value; });
  agentRow.appendChild(kindSelect);
  const facingSelect = document.createElement("select"); facingSelect.setAttribute("aria-label", "Facing");
  for (const [value, label] of [["0", "+X"], ["1", "+Z"], ["2", "-X"], ["3", "-Z"]])
    facingSelect.appendChild(new Option(label, value));
  facingSelect.addEventListener("change", () => { state.facing = Number(facingSelect.value) || 0; });
  agentRow.appendChild(makeEl("label", "", "Facing ")); agentRow.appendChild(facingSelect);
  const slotInput = numberInput(agentRow, 0, 0, 255, "Agent slot");
  button(agentRow, "Remove", () => ctx.post({ action: "remove_agent", slot: Number(slotInput.value) || 0 }));
  button(agentRow, "Clear", () => ctx.post({ action: "clear_agents" }));

  function setTool(name) { state.tool = name; syncTools(); refreshGhost(); }
  function syncTools() {
    for (const [name, btn] of toolButtons) btn.setAttribute("aria-pressed", String(state.tool === name));
  }
  function syncBrush() {
    shapeBtn.textContent = `Brush: ${state.brushShape}`; radiusInput.value = String(state.brushRadius);
    radiusOut.textContent = `r=${state.brushRadius}`;
  }
  function setMaterial(id) {
    state.materialId = id; const rgb = palette.colors[id] || [0, 0, 0];
    matSwatch.style.backgroundColor = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
    matName.textContent = `${palette.names[id] !== undefined ? palette.names[id] : id} (id ${id})`;
    for (const rec of matRows) rec.pickBtn.setAttribute("aria-pressed", String(rec.id === id));
    refreshGhost();
  }

  const planeCard = card("Work plane");
  const planeRow = row(planeCard);
  const planeToggle = document.createElement("input");
  planeToggle.type = "checkbox"; planeToggle.checked = state.workPlaneOn;
  planeToggle.addEventListener("change", () => {
    state.workPlaneOn = planeToggle.checked;
    syncPlane(); refreshGhost();
  });
  planeRow.appendChild(makeEl("label", "", ""));
  planeRow.firstChild.appendChild(planeToggle);
  planeRow.firstChild.appendChild(document.createTextNode(" Plane (Shift+P)"));
  const axisButtons = new Map();
  for (let axis = 0; axis < 3; axis++) {
    const b = button(planeRow, AXIS_NAMES[axis], () => { if (input) input.setPlaneAxis(axis); }, "sb-tool");
    b.setAttribute("aria-label", `Work plane axis ${AXIS_NAMES[axis]}`);
    axisButtons.set(axis, b);
  }
  const planeReadout = makeEl("span", "sb-plane-readout", "");
  planeRow.appendChild(planeReadout);
  button(planeRow, "-", () => { if (input) input.movePlane(-1); }).setAttribute("aria-label", "Step plane back");
  button(planeRow, "+", () => { if (input) input.movePlane(1); }).setAttribute("aria-label", "Step plane forward");

  function syncPlane() {
    planeToggle.checked = state.workPlaneOn;
    for (const [axis, btn] of axisButtons) btn.setAttribute("aria-pressed", String(state.planeAxis === axis));
    planeReadout.textContent = state.workPlaneOn
      ? `Plane ${AXIS_NAMES[state.planeAxis]} = ${state.planeIndex}` : "Plane off";
  }

  const paletteCard = card("Materials");
  const searchRow = row(paletteCard);
  const searchInput = document.createElement("input");
  searchInput.type = "search";
  searchInput.placeholder = "Search materials ( / )"; searchInput.setAttribute("aria-label", "Search materials");
  searchRow.appendChild(searchInput);
  function stateCodeOf(matId) {
    const raw = palette.states[matId]; if (typeof raw === "number") return raw;
    if (typeof raw === "string" && raw in STATE_NUM) return STATE_NUM[raw]; return 0;
  }
  function setHiddenByState(code, hide) {
    for (let id = 0; id < palette.names.length; id++) {
      if (palette.empty[id] || stateCodeOf(id) !== code) continue;
      if (hide) state.hiddenMaterials.add(id); else state.hiddenMaterials.delete(id);
    }
    syncEyes(); ctx.requestDraw(); refreshGhost();
  }
  button(searchRow, "Hide liquids", () => setHiddenByState(2, true));
  button(searchRow, "Hide gases", () => setHiddenByState(3, true));
  button(searchRow, "Show all", () => { state.hiddenMaterials.clear(); syncEyes();
    ctx.requestDraw(); refreshGhost(); });
  const matRows = [];
  const groups = new Map();
  for (let code = 0; code < stateNames.length; code++) {
    const group = makeEl("div", "sb-group"); group.appendChild(makeEl("h3", "", stateNames[code]));
    paletteCard.appendChild(group); groups.set(code, group);
  }
  for (let id = 0; id < palette.names.length; id++) {
    if (palette.empty[id]) continue;
    const group = groups.get(stateCodeOf(id)) || groups.get(0);
    if (!group) continue;
    const recRow = makeEl("div", "sb-mat-row");
    const pickBtn = makeEl("button", "sb-mat-pick", ""); pickBtn.type = "button";
    const rgb = palette.colors[id] || [0, 0, 0], sw = makeEl("span", "sb-swatch");
    sw.style.backgroundColor = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
    pickBtn.appendChild(sw); pickBtn.appendChild(makeEl("span", "sb-mat-name", palette.names[id]));
    pickBtn.addEventListener("click", () => setMaterial(id));
    const eyeBtn = makeEl("button", "sb-eye", "Hide"); eyeBtn.type = "button";
    eyeBtn.setAttribute("aria-label", `Hide material ${palette.names[id]}`);
    eyeBtn.addEventListener("click", () => {
      if (state.hiddenMaterials.has(id)) state.hiddenMaterials.delete(id); else state.hiddenMaterials.add(id);
      syncEyes(); ctx.requestDraw(); refreshGhost();
    });
    recRow.appendChild(pickBtn); recRow.appendChild(eyeBtn);
    group.appendChild(recRow);
    matRows.push({ id, row: recRow, eyeBtn, pickBtn, name: String(palette.names[id]) });
  }
  function syncEyes() {
    for (const rec of matRows) {
      const hiddenNow = state.hiddenMaterials.has(rec.id);
      rec.eyeBtn.textContent = hiddenNow ? "Show" : "Hide";
      rec.eyeBtn.classList.toggle("sb-eye-off", hiddenNow);
      rec.eyeBtn.setAttribute("aria-label", `${hiddenNow ? "Show" : "Hide"} material ${rec.name}`);
    }
  }
  searchInput.addEventListener("input", () => { const query = searchInput.value.trim().toLowerCase();
    for (const rec of matRows) rec.row.hidden = query !== "" && !rec.name.toLowerCase().includes(query);
  });

  const visCard = card("Visibility");
  const cutControls = [];
  const cutDefs = [["Cut X", sizeX, "cutX"], ["Cut Y", sizeY, "cutY"], ["Cut Z", sizeZ, "cutZ"]];
  for (const [label, size, key] of cutDefs) {
    const wrap = makeEl("div", "sb-cut");
    const slider = document.createElement("input");
    slider.type = "range"; slider.min = "0"; slider.max = String(Math.max(0, size - 1));
    slider.step = "1"; slider.value = String(state[key]); slider.setAttribute("aria-label", label);
    const out = makeEl("span", "nums", `${label.split(" ")[1]} = ${state[key]} / ${size - 1}`);
    wrap.appendChild(makeEl("span", "", label)); wrap.appendChild(slider);
    wrap.appendChild(out);
    visCard.appendChild(wrap);
    slider.addEventListener("input", () => {
      state[key] = Number(slider.value) || 0; out.textContent = `${label.split(" ")[1]} = ${state[key]} / ${size - 1}`;
      ctx.requestDraw(); refreshGhost(); });
    cutControls.push({ slider, out, key, size, label: label.split(" ")[1] });
  }
  const shellRow = row(visCard);
  const shellToggle = document.createElement("input");
  shellToggle.type = "checkbox"; shellToggle.checked = state.showShell;
  const shellLabel = makeEl("label", "", "");
  shellLabel.appendChild(shellToggle); shellLabel.appendChild(document.createTextNode(" Show shell"));
  shellRow.appendChild(shellLabel);
  shellToggle.addEventListener("change", () => {
    state.showShell = shellToggle.checked; if (shellEl) shellEl.checked = state.showShell;
    ctx.requestDraw(); refreshGhost();
  });
  button(shellRow, "Reset cuts", () => {
    state.cutX = sizeX - 1; state.cutY = sizeY - 1; state.cutZ = sizeZ - 1;
    state.showShell = false; if (shellEl) shellEl.checked = false; shellToggle.checked = false;
    for (const c of cutControls) {
      c.slider.value = String(state[c.key]); c.out.textContent = `${c.label} = ${state[c.key]} / ${c.size - 1}`;
    }
    ctx.requestDraw(); refreshGhost();
  });

  const simCard = card("Simulation");
  const tickRow = row(simCard);
  for (const n of [1, 4, 16]) button(tickRow, `+${n}t`, () => ctx.post({ action: "tick", n }))
    .setAttribute("aria-label", `Advance ${n} ticks`);
  const tickInput = numberInput(tickRow, 1, 1, 64, "Tick count");
  button(tickRow, "Ticks", () => {
    const n = Math.max(1, Math.min(64, Number(tickInput.value) || 1)); ctx.post({ action: "tick", n });
  });
  button(tickRow, "Undo", () => ctx.post({ action: "undo" }));
  button(tickRow, "Redo", () => ctx.post({ action: "redo" }));
  button(tickRow, "Snapshot", () => ctx.post({ action: "snapshot" }));
  button(tickRow, "Restore", () => ctx.post({ action: "restore" }));
  const seedRow = row(simCard);
  seedRow.appendChild(makeEl("span", "", `Seed: ${info.seed}`));
  const presetSelect = document.createElement("select"); presetSelect.setAttribute("aria-label", "Preset");
  for (const name of info.presets || []) presetSelect.appendChild(new Option(name, name));
  seedRow.appendChild(makeEl("label", "", "Preset ")); seedRow.appendChild(presetSelect);
  button(seedRow, "Load preset", () => ctx.post({ action: "preset", name: presetSelect.value }));
  const statusNow = typeof ctx.getStatus === "function" ? ctx.getStatus() : null;
  const passRefs = [];
  for (const [index, passName] of (info.pass_names || []).entries()) {
    const passRowEl = makeEl("div", "sb-pass-row");
    const check = document.createElement("input"); check.type = "checkbox";
    check.setAttribute("aria-label", passName);
    const enabledInit = statusNow && Array.isArray(statusNow.pass_enabled) ? statusNow.pass_enabled[index] : true;
    check.checked = enabledInit !== false;
    const rateInit = statusNow && Array.isArray(statusNow.pass_rates) ? statusNow.pass_rates[index] : 1;
    passRowEl.appendChild(check); passRowEl.appendChild(makeEl("span", "", passName));
    const rateInput = numberInput(passRowEl, rateInit || 1, 1, 64, `${passName} rate`);
    simCard.appendChild(passRowEl);
    passRefs.push({ check, rateInput });
  }
  if (passRefs.length) {
    button(simCard, "Apply passes", () => ctx.post({
      action: "passes", enabled: passRefs.map((r) => r.check.checked),
      rates: passRefs.map((r) => Math.max(1, Number(r.rateInput.value) || 1)) }));
  }
  const sceneRow = row(simCard);
  const sceneMsg = makeEl("span", "err", "");
  button(sceneRow, "Save scene", () => { saveScene().catch((e) => { sceneMsg.textContent = `save failed: ${e}`; }); });
  const fileInput = document.createElement("input"); fileInput.type = "file"; fileInput.accept = ".npz";
  fileInput.setAttribute("aria-label", "Load scene file");
  sceneRow.appendChild(fileInput);
  sceneRow.appendChild(sceneMsg);
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0]; if (!file) return;
    file.arrayBuffer().then(async (buf) => {
      await editQueue.flush();
      return fetch("/api/scene", {
        method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: buf,
      });
    }).then((res) => { if (!res.ok) throw new Error("load failed"); sceneMsg.textContent = ""; })
      .catch((e) => { sceneMsg.textContent = `load failed: ${e}`; });
  });
  async function saveScene() {
    await editQueue.flush();
    const res = await fetch("/api/scene");
    if (!res.ok) throw new Error("scene request failed");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob), link = makeEl("a", "");
    link.href = url; link.download = "scene.npz";
    document.body.appendChild(link); link.click(); link.remove(); URL.revokeObjectURL(url);
  }

  const inspectCard = card("Inspector");
  inspectCard.classList.add("sb-inspect");
  const inspector = createInspector(inspectCard, {
    onVision: (cells, aim) => { state.visionCells = cells; state.visionAim = aim; refreshGhost(); },
  });
  const refs = makeEl("details", "sb-refs");
  refs.appendChild(makeEl("summary", "", "Reference views (side and top, read-only)"));
  for (const canvasId of ["side", "top"]) {
    const canvasEl = document.getElementById(canvasId);
    const section = canvasEl && canvasEl.closest ? canvasEl.closest("section") : null;
    if (section) refs.appendChild(section);
  }
  root.appendChild(refs);
  refs.addEventListener("toggle", () => ctx.requestDraw());
  const helpCard = card("Controls");
  const helpDetails = makeEl("details", "sb-help");
  helpDetails.appendChild(makeEl("summary", "", "Mouse and keyboard bindings"));
  const helpList = makeEl("ul", "");
  const helpLines = [
    "LMB: apply tool. Shift+LMB: invert Attach/Erase or Heat/Cool.",
    "RMB drag: orbit. Short RMB: erase. MMB drag or Shift+RMB: pan. Short MMB or Alt+LMB: pick material.",
    "Wheel: zoom. Shift+Wheel: step work plane. Alt+LMB drag: orbit (trackpad). Space+LMB drag: pan.",
    "Tools: T attach, R erase, B box, H heat/cool, C charge, I inspect, G spawn agent.",
    "Box: drag two corners on the surface, move mouse vertically for height, click to commit, Esc cancels.",
    "Work plane: X/Y/Z reorient, PageUp/PageDown step, Shift+P toggle.",
    "Brush: [ ] radius, V shape. WASD/Q/E pan focus. F focus, Shift+F reset 3D.",
    "Space tap or P: pause. Dot/ArrowRight: +1 tick (Shift +4). Ctrl+Z undo, Ctrl+Y redo. / searches.",
  ];
  for (const line of helpLines) helpList.appendChild(makeEl("li", "", line));
  helpDetails.appendChild(helpList);
  helpCard.appendChild(helpDetails);

  if (view3d && typeof view3d.setSandbox === "function") view3d.setSandbox(packSandboxVoxels);
  input = attachSandboxInput(sandboxLive.view3d, {
    state,
    info: () => info,
    snap: () => ctx.getSnap(),
    selected: () => ctx.getSelected(),
    postEdit: (edit) => editQueue.push(edit),
    postControl: (cmd) => ctx.post(cmd),
    onInspect: (cell) => inspector.inspectCell(cell.x, cell.y, cell.z),
    onPickMaterial: (id) => setMaterial(id),
    onSelect: (x, y, z) => ctx.onSelect(x, y, z),
    onToolChange: () => syncTools(),
    onPlaneChange: () => syncPlane(),
    onBrushChange: () => syncBrush(),
    focusSearch: () => { searchInput.focus(); searchInput.select(); },
    togglePause: () => ctx.togglePause(),
  });
  syncTools(); syncBrush(); syncPlane(); syncEyes(); setMaterial(state.materialId);
  return { state, inspector, setTool, setMaterial, refreshGhost: () => refreshGhost(), flushEdits: editQueue.flush,
    dropPendingEdits: editQueue.dropPending, onStatus: sandboxLive.onStatus, onSnapshot: sandboxLive.onSnapshot,
    focusSearch: () => { searchInput.focus(); searchInput.select(); } };
}
