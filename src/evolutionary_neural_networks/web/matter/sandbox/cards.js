// Sandbox dock cards: tool, plane, material, visibility, simulation,
// inspector, and help builders shared by ui.js through one
// state object. All dynamic text uses createElement and textContent.
import { createInspector } from "./inspect.js";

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

function _card(u, title) {
  const c = makeEl("section", "sb-card"); c.appendChild(makeEl("h2", "", title));
  u.root.appendChild(c); return c;
}
function _row(parent) { const r = makeEl("div", "sb-row"); parent.appendChild(r); return r; }
function _button(parent, text, fn, className) {
  const b = makeEl("button", className || "", text); b.type = "button";
  b.addEventListener("click", fn); parent.appendChild(b); return b;
}
function _numberInput(parent, value, min, max, label) {
  const el = document.createElement("input"); el.type = "number";
  if (label) el.setAttribute("aria-label", label);
  el.value = String(value); el.min = String(min); el.max = String(max); el.step = "1";
  parent.appendChild(el); return el;
}
function _refreshGhost(u) { if (u.input) u.input.refreshGhost(); }

export function setTool(u, name) { u.state.tool = name; syncTools(u); _refreshGhost(u); }
export function syncTools(u) {
  const tool = u.state.tool;
  u.heatRow.hidden = tool !== "heat";
  u.chargeRow.hidden = tool !== "charge";
  u.agentRow.hidden = tool !== "spawn";
  u.inspectCard.hidden = tool !== "inspect";
  u.brushRow.hidden = ["inspect", "spawn", "box"].includes(tool);
  u.matRow.hidden = !["attach", "box"].includes(tool);
  if (u.input) u.input.cancelBox(); // A box of the last tool must not take the next click.
  if (tool === "inspect") { u.inspector.refresh(); inspectSelection(u); }
  else u.inspector.clearAgent(); // Another agent can take the slot while this tool is not in use.
  for (const [name, btn] of u.toolButtons) btn.setAttribute("aria-pressed", String(u.state.tool === name));
}
// Show the cell and the agent that the person selected in any view or in the table.
export function inspectSelection(u) {
  const cell = u.ctx.getSelected();
  if (!cell || u.state.tool !== "inspect") return;
  u.inspector.inspectCell(cell.x, cell.y, cell.z);
  if (cell.slot === undefined) u.inspector.clearAgent();
  else u.inspector.inspectAgent(cell.slot);
}
export function syncBrush(u) {
  u.shapeBtn.textContent = `Brush: ${u.state.brushShape}`; u.radiusInput.value = String(u.state.brushRadius);
  u.radiusOut.textContent = `r=${u.state.brushRadius}`;
}
export function applyMaterial(u, id) {
  u.state.materialId = id; const rgb = u.palette.colors[id] || [0, 0, 0];
  u.matSwatch.style.backgroundColor = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  u.matName.textContent = `${u.palette.names[id] !== undefined ? u.palette.names[id] : id} (id ${id})`;
  for (const rec of u.matRows) rec.pickBtn.setAttribute("aria-pressed", String(rec.id === id));
  _refreshGhost(u);
}

export function buildToolsCard(u) {
  const toolsCard = _card(u, "Tools");
  const toolRow = _row(toolsCard);
  toolRow.classList.add("tool-grid");
  const keys = { attach: "T", erase: "R", box: "B", heat: "H", charge: "C", inspect: "I", spawn: "G" };
  for (const [name, label] of TOOLS) {
    const b = _button(toolRow, label, () => setTool(u, name), "sb-tool"); u.toolButtons.set(name, b);
    b.appendChild(makeEl("kbd", "", keys[name]));
    b.setAttribute("aria-keyshortcuts", keys[name]);
  }
  buildBrush(u, toolsCard);
  buildToolOptions(u, toolsCard);
  const history = makeEl("div", "history");
  document.getElementById("reset-3d").before(history);
  _button(history, "Undo", () => u.ctx.post({ action: "undo" })).title = "Undo (Ctrl+Z)";
  _button(history, "Redo", () => u.ctx.post({ action: "redo" })).title = "Redo (Ctrl+Y)";
}

function buildBrush(u, toolsCard) {
  const state = u.state;
  const brushRow = u.brushRow = _row(toolsCard);
  u.shapeBtn = _button(brushRow, "Brush: cube", () => {
    state.brushShape = state.brushShape === "sphere" ? "cube" : "sphere"; syncBrush(u); _refreshGhost(u);
  });
  const radiusInput = document.createElement("input");
  radiusInput.type = "range"; radiusInput.min = "0"; radiusInput.max = "8"; radiusInput.value = "0";
  radiusInput.setAttribute("aria-label", "Brush radius");
  brushRow.appendChild(makeEl("label", "", "Radius "));
  brushRow.appendChild(radiusInput);
  u.radiusInput = radiusInput;
  u.radiusOut = makeEl("span", "nums", "r=0");
  brushRow.appendChild(u.radiusOut);
  radiusInput.addEventListener("input", () => {
    state.brushRadius = Number(radiusInput.value) || 0; syncBrush(u); _refreshGhost(u);
  });
  const matRow = u.matRow = _row(toolsCard);
  u.matSwatch = makeEl("span", "sb-swatch");
  u.matName = makeEl("span", "", "");
  matRow.appendChild(makeEl("label", "", "Material "));
  matRow.appendChild(u.matSwatch); matRow.appendChild(u.matName);
}

function buildToolOptions(u, toolsCard) {
  const { state, info } = u;
  const heatRow = u.heatRow = _row(toolsCard);
  heatRow.appendChild(makeEl("label", "", "Temp °C "));
  const tempInput = _numberInput(heatRow, state.tempValue, -200, 2000, "Temperature (Celsius)");
  tempInput.addEventListener("change", () => { state.tempValue = Number(tempInput.value) || 0; });
  for (const preset of [-20, 20, 850]) _button(heatRow, `${preset}°C`, () => {
    tempInput.value = String(preset); state.tempValue = preset; });
  u.chargeRow = _row(toolsCard);
  u.chargeRow.appendChild(makeEl("label", "", "Charge "));
  const chargeInput = _numberInput(u.chargeRow, 0, -127, 127, "Charge");
  chargeInput.addEventListener("change", () => { state.chargeValue = Number(chargeInput.value) || 0; });
  const agentRow = u.agentRow = _row(toolsCard);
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
  agentRow.appendChild(makeEl("label", "", "Slot"));
  const slotInput = _numberInput(agentRow, 0, 0, 255, "Agent slot");
  _button(agentRow, "Remove", () => u.ctx.post({ action: "remove_agent", slot: Number(slotInput.value) || 0 }));
  _button(agentRow, "Clear agents", () => u.ctx.post({ action: "clear_agents" }));
}

export function syncPlane(u) {
  u.planeToggle.checked = u.state.workPlaneOn;
  for (const [axis, btn] of u.axisButtons) btn.setAttribute("aria-pressed", String(u.state.planeAxis === axis));
  u.planeReadout.textContent = u.state.workPlaneOn
    ? `Layer ${AXIS_NAMES[u.state.planeAxis]} = ${u.state.planeIndex}` : "Plane off";
}

export function buildPlaneCard(u) {
  const state = u.state;
  const planeCard = _card(u, "Work plane");
  const planeRow = _row(planeCard);
  const planeToggle = document.createElement("input");
  planeToggle.type = "checkbox"; planeToggle.checked = state.workPlaneOn;
  planeToggle.addEventListener("change", () => {
    state.workPlaneOn = planeToggle.checked;
    syncPlane(u); _refreshGhost(u);
  });
  u.planeToggle = planeToggle;
  planeRow.appendChild(makeEl("label", "", ""));
  planeRow.firstChild.appendChild(planeToggle);
  planeRow.firstChild.appendChild(document.createTextNode(" Enabled (Shift+P)"));
  for (let axis = 0; axis < 3; axis++) {
    const b = _button(planeRow, AXIS_NAMES[axis], () => { if (u.input) u.input.setPlaneAxis(axis); }, "sb-tool");
    b.setAttribute("aria-label", `Work plane axis ${AXIS_NAMES[axis]}`);
    u.axisButtons.set(axis, b);
  }
  u.planeReadout = makeEl("span", "sb-plane-readout", "");
  const stepRow = _row(planeCard);
  stepRow.appendChild(u.planeReadout);
  _button(stepRow, "−", () => { if (u.input) u.input.movePlane(-1); }).setAttribute("aria-label", "Step plane back");
  _button(stepRow, "+", () => { if (u.input) u.input.movePlane(1); }).setAttribute("aria-label", "Step plane forward");
}

function _stateCodeOf(u, matId) {
  const raw = u.palette.states[matId]; if (typeof raw === "number") return raw;
  if (typeof raw === "string" && raw in STATE_NUM) return STATE_NUM[raw]; return 0;
}
function _setHiddenByState(u, code, hide) {
  for (let id = 0; id < u.palette.names.length; id++) {
    if (u.palette.empty[id] || _stateCodeOf(u, id) !== code) continue;
    if (hide) u.state.hiddenMaterials.add(id); else u.state.hiddenMaterials.delete(id);
  }
  syncEyes(u); u.ctx.requestDraw(); _refreshGhost(u);
}
export function syncEyes(u) {
  for (const rec of u.matRows) {
    const hiddenNow = u.state.hiddenMaterials.has(rec.id);
    rec.eyeBtn.textContent = hiddenNow ? "Show" : "Hide";
    rec.eyeBtn.classList.toggle("sb-eye-off", hiddenNow);
    rec.eyeBtn.setAttribute("aria-label", `${hiddenNow ? "Show" : "Hide"} material ${rec.name}`);
  }
}
function _materialRows(u, groups) {
  const palette = u.palette;
  for (let id = 0; id < palette.names.length; id++) {
    if (palette.empty[id]) continue;
    const group = groups.get(_stateCodeOf(u, id)) || groups.get(0);
    if (!group) continue;
    const recRow = makeEl("div", "sb-mat-row");
    const pickBtn = makeEl("button", "sb-mat-pick", ""); pickBtn.type = "button";
    const rgb = palette.colors[id] || [0, 0, 0], sw = makeEl("span", "sb-swatch");
    sw.style.backgroundColor = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
    pickBtn.appendChild(sw); pickBtn.appendChild(makeEl("span", "sb-mat-name", palette.names[id]));
    pickBtn.title = palette.names[id];
    pickBtn.addEventListener("click", () => {
      applyMaterial(u, id);
      if (u.state.tool !== "box") setTool(u, "attach");
    });
    const eyeBtn = makeEl("button", "sb-eye", "Hide"); eyeBtn.type = "button";
    eyeBtn.setAttribute("aria-label", `Hide material ${palette.names[id]}`);
    eyeBtn.addEventListener("click", () => {
      if (u.state.hiddenMaterials.has(id)) u.state.hiddenMaterials.delete(id); else u.state.hiddenMaterials.add(id);
      syncEyes(u); u.ctx.requestDraw(); _refreshGhost(u);
    });
    recRow.appendChild(pickBtn); recRow.appendChild(eyeBtn);
    group.appendChild(recRow);
    u.matRows.push({ id, row: recRow, eyeBtn, pickBtn, name: String(palette.names[id]) });
  }
}
export function buildPaletteCard(u) {
  const paletteCard = _card(u, "Materials");
  const searchRow = _row(paletteCard);
  const searchInput = document.createElement("input");
  searchInput.type = "search";
  searchInput.placeholder = "Search materials  /"; searchInput.setAttribute("aria-label", "Search materials");
  searchRow.appendChild(searchInput);
  u.searchInput = searchInput;
  _button(searchRow, "Hide liquids", () => _setHiddenByState(u, 2, true));
  _button(searchRow, "Hide gases", () => _setHiddenByState(u, 3, true));
  _button(searchRow, "Show all", () => { u.state.hiddenMaterials.clear(); syncEyes(u);
    u.ctx.requestDraw(); _refreshGhost(u); });
  const groups = new Map();
  for (let code = 0; code < u.stateNames.length; code++) {
    const group = makeEl("div", "sb-group"); group.appendChild(makeEl("h3", "", u.stateNames[code]));
    paletteCard.appendChild(group); groups.set(code, group);
  }
  _materialRows(u, groups);
  const empty = makeEl("p", "muted", "No materials match your search.");
  empty.hidden = true;
  paletteCard.appendChild(empty);
  searchInput.addEventListener("input", () => { const query = searchInput.value.trim().toLowerCase();
    for (const rec of u.matRows) rec.row.hidden = query !== "" && !rec.name.toLowerCase().includes(query);
    empty.hidden = u.matRows.some((rec) => !rec.row.hidden);
  });
  searchInput.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    const match = paletteCard.querySelector(".sb-mat-row:not([hidden]) .sb-mat-pick");
    if (match) { match.click(); match.focus(); }
  });
}

function _resetCuts(u) {
  u.state.cutX = u.sizeX - 1; u.state.cutY = u.sizeY - 1; u.state.cutZ = u.sizeZ - 1;
  u.state.showShell = false; if (u.shellEl) u.shellEl.checked = false; u.shellToggle.checked = false;
  for (const c of u.cutControls) {
    c.slider.value = String(u.state[c.key]); c.out.textContent = `${c.label} = ${u.state[c.key]} / ${c.size - 1}`;
  }
  u.ctx.requestDraw(); _refreshGhost(u);
}

export function buildVisibilityCard(u) {
  const state = u.state;
  const visCard = _card(u, "Visibility");
  const cutDefs = [["Cut X", u.sizeX, "cutX"], ["Cut Y", u.sizeY, "cutY"], ["Cut Z", u.sizeZ, "cutZ"]];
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
      u.ctx.requestDraw(); _refreshGhost(u); });
    u.cutControls.push({ slider, out, key, size, label: label.split(" ")[1] });
  }
  const shellRow = _row(visCard);
  const shellToggle = document.createElement("input");
  shellToggle.type = "checkbox"; shellToggle.checked = state.showShell;
  u.shellToggle = shellToggle;
  const shellLabel = makeEl("label", "", "");
  shellLabel.appendChild(shellToggle); shellLabel.appendChild(document.createTextNode(" Show shell"));
  shellRow.appendChild(shellLabel);
  shellToggle.addEventListener("change", () => {
    state.showShell = shellToggle.checked; if (u.shellEl) u.shellEl.checked = state.showShell;
    u.ctx.requestDraw(); _refreshGhost(u);
  });
  _button(shellRow, "Reset cuts", () => _resetCuts(u));
}

async function _saveScene(u) {
  await u.editQueue.flush();
  const res = await fetch("/api/scene");
  if (!res.ok) throw new Error("scene request failed");
  const blob = await res.blob();
  const url = URL.createObjectURL(blob), link = makeEl("a", "");
  link.href = url; link.download = "scene.npz";
  document.body.appendChild(link); link.click(); link.remove(); URL.revokeObjectURL(url);
}
async function _loadSceneFile(u, file) {
  const body = await file.arrayBuffer();
  await u.editQueue.flush();
  const res = await fetch("/api/scene", {
    method: "POST", headers: { "Content-Type": "application/octet-stream" }, body });
  if (!res.ok) throw new Error((await res.json()).error);
  const info = await (await fetch("/api/info", { cache: "no-store" })).json();
  // The cards and the camera fit one grid size. The next status poll updates everything else.
  if (String(info.shape) !== String(u.info.shape)) location.reload();
  u.lastPasses = null;
}
function _buildSceneRow(u, simCard) {
  const sceneRow = _row(simCard);
  const sceneMsg = makeEl("span", "err", "");
  u.sceneMsg = sceneMsg;
  _button(sceneRow, "Save scene", () => {
    _saveScene(u).catch((e) => { sceneMsg.textContent = `save failed: ${e}`; }); });

  const fileInput = document.createElement("input"); fileInput.type = "file"; fileInput.accept = ".npz";
  fileInput.setAttribute("aria-label", "Load scene file");
  sceneRow.appendChild(fileInput);
  sceneRow.appendChild(sceneMsg);
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0]; if (!file) return;
    sceneMsg.textContent = "";
    _loadSceneFile(u, file).catch((e) => { sceneMsg.textContent = `load failed: ${e.message}`; });
    fileInput.value = ""; // The same file can load again.
  });
}

export function buildSimulationCard(u) {
  const info = u.info;
  const simCard = _card(u, "Simulation");
  const tickRow = _row(simCard);
  for (const n of [1, 4, 16]) _button(tickRow, `+${n}t`, () => u.ctx.post({ action: "tick", n }))
    .setAttribute("aria-label", `Advance ${n} ticks`);
  const tickInput = _numberInput(tickRow, 1, 1, 64, "Tick count");
  _button(tickRow, "Advance", () => {
    const n = Math.max(1, Math.min(64, Number(tickInput.value) || 1)); u.ctx.post({ action: "tick", n });
  });
  _button(tickRow, "Snapshot", () => u.ctx.post({ action: "snapshot" }));
  _button(tickRow, "Restore", () => u.ctx.post({ action: "restore" }));
  const seedRow = _row(simCard);
  const presetSelect = document.createElement("select"); presetSelect.setAttribute("aria-label", "Preset");
  for (const name of info.presets || []) presetSelect.appendChild(new Option(name, name));
  seedRow.appendChild(makeEl("label", "", "Preset ")); seedRow.appendChild(presetSelect);
  _button(seedRow, "Load preset", () => u.ctx.post({ action: "preset", name: presetSelect.value }));
  const statusNow = typeof u.ctx.getStatus === "function" ? u.ctx.getStatus() : null;
  const passes = _card(u, "Physics passes · rate");
  const passRefs = [];
  for (const [index, passName] of (info.pass_names || []).entries()) {
    const passRowEl = makeEl("div", "sb-pass-row");
    const check = document.createElement("input"); check.type = "checkbox";
    check.setAttribute("aria-label", passName);
    const enabledInit = statusNow && Array.isArray(statusNow.pass_enabled) ? statusNow.pass_enabled[index] : true;
    check.checked = enabledInit !== false;
    const rateInit = statusNow && Array.isArray(statusNow.pass_rates) ? statusNow.pass_rates[index] : 1;
    passRowEl.appendChild(check); passRowEl.appendChild(makeEl("span", "", passName));
    const rateInput = _numberInput(passRowEl, rateInit || 1, 1, 64, `${passName} rate`);
    passes.appendChild(passRowEl);
    passRefs.push({ check, rateInput });
  }
  u.passRefs = passRefs;
  if (passRefs.length) {
    _button(passes, "Apply passes", () => u.ctx.post({
      action: "passes", enabled: passRefs.map((r) => r.check.checked),
      rates: passRefs.map((r) => Math.max(1, Number(r.rateInput.value) || 1)) }));
  }
  _buildSceneRow(u, _card(u, "Scene files"));
}

// Follow passes that the server changed, for example with Ticks/step, but keep a value the user is typing.
export function syncPasses(u, status) {
  const { pass_rates: rates, pass_enabled: enabled } = status || {};
  if (!Array.isArray(rates) || !Array.isArray(enabled)) return;
  const passes = `${rates}|${enabled}`;
  if (passes === u.lastPasses) return;
  u.lastPasses = passes;
  u.passRefs.forEach(({ check, rateInput }, index) => {
    rateInput.value = String(rates[index]); check.checked = enabled[index];
  });
}

export function buildInspectorCard(u) {
  const inspectCard = u.inspectCard = _card(u, "Inspector");
  inspectCard.classList.add("sb-inspect");
  u.inspector = createInspector(inspectCard, {
    stateNames: u.stateNames,
    isOpen: () => u.state.tool === "inspect" && !document.hidden,
    onVision: (cells, aim) => { u.state.visionCells = cells; u.state.visionAim = aim; _refreshGhost(u); },
  });
  const refs = makeEl("details", "sb-refs");
  refs.appendChild(makeEl("summary", "", "Reference views (side and top, read-only)"));
  for (const canvasId of ["side", "top"]) {
    const canvasEl = document.getElementById(canvasId);
    const section = canvasEl && canvasEl.closest ? canvasEl.closest("section") : null;
    if (section) refs.appendChild(section);
  }
  u.root.appendChild(refs);
  refs.addEventListener("toggle", () => u.ctx.requestDraw());
  return u.inspector;
}

export function buildHelpCard(u) {
  const helpCard = _card(u, "Controls");
  const helpDetails = makeEl("details", "sb-help");
  helpDetails.open = true;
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
}
