// Matter viewer entry point: polling, control posts, DOM updates, keyboard
// shortcuts, and pointer mapping. All dynamic text goes through textContent
// or createTextNode; no HTML strings are built.
import { decodeSnapshot, dequantize, materialAt, topAt } from "./decode.js";
import { FACING_LABELS, drawSideView, drawTopView } from "./canvas.js";
import { createView3D } from "./view3d/view3d.js";
import { initTraining } from "./training.js";
import { createDock } from "./dock.js";
import { initSandbox } from "./sandbox/ui.js";
import { createPlaybarController } from "./playbar.js";
import { createEnergyChart } from "./metrics_chart.js";

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), pause: $("pause"), step: $("step"), speed: $("speed"), spt: $("spt"), seed: $("seed"),
  reset: $("reset"), theme: $("theme"), message: $("message"), view3dCanvas: $("view3d"),
  fallback3d: $("fallback3d"), controls3d: $("controls3d"), shell: $("show-shell"), cutY: $("cut-y"),
  cutYReadout: $("cut-y-readout"), cutZSlice: $("cut-z-slice"), reset3d: $("reset-3d"), depth: $("depth"),
  depthReadout: $("depth-readout"), overlay: $("overlay"), overlayScale: $("overlay-scale"), side: $("side"),
  top: $("top"), cellInfo: $("cell-info"), agentInfo: $("agent-info"), world: $("world"), agents: $("agents"),
  playbarEl: $("playbar"), perfToggle: $("perf-toggle"), compileBanner: $("compile-banner"), perfPanel: $("perf-panel"),
};

let info = null, snap = null, version = -1, status = null, view3d = null, sandbox = null, playbar = null;
let energyChart = null;
let refreshingState = false, refreshAgain = false, stateSeq = 0, appliedStateSeq = 0;
let selected = null; // {x, y, z} or null. With a `slot`, the selection is that agent and moves with it.
let dock = null; // The tabbed panel next to the 3D view.

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function fmt(x, digits = 2) { return x === null || x === undefined || !Number.isFinite(Number(x)) ? "–" : Number(x).toFixed(digits); }

function makeEl(tag, className, text) {
  const node = document.createElement(tag); if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function addRow(parent, label, value) {
  parent.appendChild(makeEl("span", "", label));
  const val = makeEl("b", "", value); parent.appendChild(val); return val;
}

function overlayNames() { return info && info.overlays && info.overlays.length ? info.overlays : snap ? Object.keys(snap.overlays) : ["temp", "light", "odor", "sound"]; }

function materialName(matId) { const names = (info.palette && info.palette.names) || []; return names[matId] !== undefined ? names[matId] : `material ${matId}`; }

function materialState(matId) {
  const states = (info.palette && info.palette.states) || [], state = states[matId];
  if (typeof state === "string") return state;
  if (typeof state === "number") return (info.state_names || [])[state] || `state ${state}`;
  return "–";
}

function carryName(agent) { return agent.inv_has ? materialName(agent.inv_mat) : "none"; }

function currentZ() { return Number(els.depth.value) || 0; }

function setZ(z) {
  if (!info) return;
  showZ(z);
  draw();
}

function showZ(z) {
  const maxZ = info.shape[2] - 1, clamped = Math.min(maxZ, Math.max(0, z));
  els.depth.value = String(clamped); els.depthReadout.textContent = `z = ${clamped} / ${maxZ}`;
}

function draw() {
  if (!snap || !info) return;
  const [sizeX, sizeY, sizeZ] = snap.shape;
  els.side.style.setProperty("--canvas-aspect", String(sizeX / Math.max(1, sizeY)));
  els.top.style.setProperty("--canvas-aspect", String(sizeX / Math.max(1, sizeZ)));
  const opts = { z: currentZ(), overlay: els.overlay.value || "none", selected, cssVar: css };
  const refs = els.side.closest("details");
  if (!refs || refs.open) {
    drawSideView(els.side, snap, info, opts); drawTopView(els.top, snap, info, opts);
  }
  draw3d();
}

// Mirrors the shared selection, overlay, and depth cutaway into the 3D
// view. Cut Z follows the depth slider only while its checkbox is set.
function draw3d() {
  if (!view3d || !view3d.supported || !snap || !info) return;
  const cutZ = els.cutZSlice.checked ? currentZ() : info.shape[2] - 1;
  const opts = { showShell: els.shell.checked, cutY: Number(els.cutY.value), cutZ };
  if (sandbox) Object.assign(opts, { cutX: sandbox.state.cutX, cutY: sandbox.state.cutY, cutZ: sandbox.state.cutZ,
    showShell: sandbox.state.showShell, hiddenMaterials: sandbox.state.hiddenMaterials });
  view3d.update(snap, opts, els.overlay.value || "none", selected);
}

function renderOverlayScale() {
  const name = els.overlay.value;
  const layer = name && snap ? snap.overlays[name] : null;
  if (!layer) { els.overlayScale.textContent = ""; return; }
  const range = layer.range || layer;
  const unit = name === "temp" ? " °C" : "";
  els.overlayScale.textContent = `${fmt(range.lo, 2)}${unit} → ${fmt(range.hi, 2)}${unit}`;
}

function selectedAgent() {
  if (!snap || !selected) return null;
  if (selected.slot !== undefined) return snap.agents.find((a) => a.slot === selected.slot) || null;
  const here = snap.agents.filter((a) => a.x === selected.x && a.y === selected.y && a.z === selected.z);
  return here.find((a) => a.alive) || here[0] || null;
}

function followSelectedAgent() {
  if (selected?.slot === undefined) return;
  const agent = selectedAgent();
  if (!agent?.alive) { selected.slot = undefined; return; } // Its slot can go to another agent.
  const onSlice = Number(els.depth.value) === selected.z;
  selected = { x: agent.x, y: agent.y, z: agent.z, slot: agent.slot };
  if (onSlice) showZ(agent.z); // Keep a slice that the user moved away from the agent.
}

// A selection on the cell of a living agent selects the agent, so each view can pick one.
function select(cell) {
  selected = { x: cell.x, y: cell.y, z: cell.z, slot: cell.slot };
  const agent = selectedAgent();
  if (agent && agent.alive) selected.slot = agent.slot;
  setZ(cell.z);
  renderCell();
  renderAgentsTable();
  if (sandbox) sandbox.onSelection();
}

function renderCell() {
  els.cellInfo.replaceChildren();
  els.agentInfo.replaceChildren();
  if (!snap || !selected) {
    els.cellInfo.className = "muted";
    els.cellInfo.textContent = "Click a cell or an agent in any view.";
    return;
  }
  els.cellInfo.className = "stats";
  const { x, y, z } = selected;
  addRow(els.cellInfo, "Coordinates", `(${x}, ${y}, ${z})`);
  const matId = materialAt(snap, x, y, z);
  const colors = (info.palette && info.palette.colors) || [];
  const rgb = colors[matId] || [0, 0, 0];
  const matVal = addRow(els.cellInfo, "Material", "");
  const swatch = makeEl("span", "swatch");
  swatch.style.backgroundColor = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  matVal.appendChild(swatch);
  matVal.appendChild(document.createTextNode(`${matId >= 0 ? materialName(matId) : "outside"} · ${materialState(matId)}`));
  for (const name of overlayNames()) {
    const layer = snap.overlays[name];
    if (!layer) continue;
    const unit = name === "temp" ? " °C" : "";
    addRow(els.cellInfo, name, `${fmt(dequantize(layer, x, y, z), 3)}${unit}`);
  }

  const agent = selectedAgent();
  if (!agent) {
    els.agentInfo.appendChild(makeEl("div", "muted", "No agent in this cell."));
    return;
  }
  els.agentInfo.appendChild(makeEl("h2", "", "Agent"));
  const box = makeEl("div", "stats");
  addRow(box, "Slot", String(agent.slot));
  addRow(box, "Status", agent.alive ? "alive" : "dead");
  addRow(box, "Pos", `(${agent.x}, ${agent.y}, ${agent.z})`);
  addRow(box, "Facing", FACING_LABELS[agent.facing] || String(agent.facing));
  addRow(box, "Energy", fmt(agent.energy, 2));
  addRow(box, "Health", fmt(agent.health, 2));
  addRow(box, "Oxygen", fmt(agent.oxygen * 100, 0) + "%");
  addRow(box, "Body temp", `${fmt(agent.body_temp, 2)} °C`);
  addRow(box, "Grounded", agent.grounded ? "yes" : "no");
  addRow(box, "Carrying", carryName(agent));
  els.agentInfo.appendChild(box);
}

function renderWorld() {
  els.world.replaceChildren();
  if (!snap || !info) return;
  const alive = snap.agents.filter((a) => a.alive);
  const mean = (key) => (alive.length ? alive.reduce((sum, a) => sum + Number(a[key] || 0), 0) / alive.length : null);
  addRow(els.world, "Grid", `${info.shape[0]} × ${info.shape[1]} × ${info.shape[2]}`);
  addRow(els.world, "Alive", `${alive.length} / ${info.num_agents}`);
  addRow(els.world, "Mean energy", fmt(mean("energy"), 2));
  addRow(els.world, "Mean health", fmt(mean("health"), 2));
  addRow(els.world, "Seed", String(status ? status.seed : info.seed));
}

function renderAgentsTable() {
  els.agents.replaceChildren();
  if (!snap) return;
  const current = selectedAgent();
  for (const agent of snap.agents) {
    const row = document.createElement("tr");
    if (agent === current) row.className = "selected";
    const cells = [
      String(agent.slot),
      agent.alive ? "alive" : "dead",
      `(${agent.x}, ${agent.y}, ${agent.z})`,
      FACING_LABELS[agent.facing] || String(agent.facing),
      fmt(agent.energy, 1),
      fmt(agent.health, 1),
      carryName(agent),
    ];
    for (const text of cells) row.appendChild(makeEl("td", "", text));
    row.addEventListener("click", () => select(agent));
    els.agents.appendChild(row);
  }
}

function renderPanels() {
  renderCell();
  renderWorld();
  renderAgentsTable();
  renderOverlayScale();
  if (energyChart && snap) void energyChart.update(snap.step);
}

// Control posts, optimistic toggling, and status rendering live in playbar.js.
function post(body) { return playbar ? playbar.post(body) : Promise.resolve(); }

function togglePause() { if (playbar) void playbar.togglePause(); }

function cellFromEvent(ev, canvas, sizeX, sizeY) {
  const rect = canvas.getBoundingClientRect();
  const col = Math.floor((ev.clientX - rect.left) / rect.width * sizeX), row = Math.floor((ev.clientY - rect.top) / rect.height * sizeY);
  if (col < 0 || row < 0 || col >= sizeX || row >= sizeY) return null;
  return { col, row };
}

const systemDark = window.matchMedia("(prefers-color-scheme: dark)");

function updateThemeButton() {
  els.theme.textContent = effectiveTheme() === "dark" ? "Light mode" : "Dark mode";
}

function wireTheme() {
  try {
    const theme = localStorage.getItem("matter-theme");
    if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
  } catch { /* Use the system theme. */ }
  updateThemeButton();
  systemDark.addEventListener("change", () => {
    if (document.documentElement.dataset.theme) return;
    updateThemeButton();
    draw();
  });
  els.theme.addEventListener("click", () => {
    const effective = effectiveTheme();
    document.documentElement.dataset.theme = effective === "dark" ? "light" : "dark";
    try { localStorage.setItem("matter-theme", effectiveTheme()); } catch { /* Storage may be blocked. */ }
    updateThemeButton();
    draw();
  });
}

function wireControls() {
  els.depth.addEventListener("input", () => setZ(currentZ()));
  els.shell.addEventListener("change", draw);
  els.cutZSlice.addEventListener("change", draw);
  els.cutY.addEventListener("input", () => { els.cutYReadout.textContent = `y = ${els.cutY.value} / ${els.cutY.max}`; draw(); });
  els.reset3d.addEventListener("click", () => { if (view3d && view3d.supported) view3d.resetCamera(); });
  window.addEventListener("resize", () => { if (view3d && view3d.supported) view3d.resize(); });
  els.overlay.addEventListener("change", () => {
    renderOverlayScale();
    draw();
  });
  els.side.addEventListener("click", (ev) => {
    if (!snap || !info) return;
    const [sizeX, sizeY] = snap.shape;
    const cell = cellFromEvent(ev, els.side, sizeX, sizeY);
    if (!cell) return;
    select({ x: cell.col, y: sizeY - 1 - cell.row, z: currentZ() });
  });
  els.top.addEventListener("click", (ev) => {
    if (!snap || !info) return;
    const [sizeX, , sizeZ] = snap.shape;
    const cell = cellFromEvent(ev, els.top, sizeX, sizeZ);
    if (!cell) return;
    const agent = snap.agents.find((a) => a.alive && a.x === cell.col && a.z === cell.row);
    select(agent || { x: cell.col, y: topAt(snap, cell.col, cell.row).topY, z: cell.row });
  });
  window.addEventListener("keydown", (ev) => {
    const tag = ev.target && ev.target.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (sandbox) return; // sandbox input owns the keyboard in sandbox mode
    if (ev.key === " ") {
      if (tag === "BUTTON") return; // the focused button handles Space itself
      ev.preventDefault();
      togglePause();
    } else if (ev.key === "ArrowRight" && status && status.paused) {
      ev.preventDefault();
      post({ action: "step" });
    } else if (ev.key === "[") {
      setZ(currentZ() - 1);
    } else if (ev.key === "]") {
      setZ(currentZ() + 1);
    }
  });
}

function effectiveTheme() {
  const set = document.documentElement.dataset.theme;
  return set === "light" || set === "dark" ? set : systemDark.matches ? "dark" : "light";
}

function updateCueColors(step) {
  const cues = info?.replay?.cue_colors;
  if (!cues) return;
  const index = cues.starts.findLastIndex(start => start <= step);
  if (index === cues.current) return;
  cues.current = index;
  const colors = info.palette.colors.slice();
  cues.ids.forEach((id, i) => { colors[id] = cues.colors[index][i]; });
  info.palette = { ...info.palette, colors };
  if (view3d?.supported) view3d.setInfo(info);
}

async function fetchState(v) {
  const seq = ++stateSeq;
  const r = await fetch(`/api/state?v=${v}`, { cache: "no-store" });
  if (r.status !== 200) return false;
  const header = r.headers.get("X-Version");
  const nextVersion = header === null ? version + 1 : Number(header);
  const raw = await r.json();
  // An older request's response must not roll back a newer one. Order by request, not X-Version (it restarts at 0).
  if (seq < appliedStateSeq) return false;
  appliedStateSeq = seq; version = nextVersion;
  snap = decodeSnapshot(raw);
  // The sandbox cards and the camera fit one grid size, and a reset, preset, or scene can bring another one.
  if (sandbox && String(snap.shape) !== String(info.shape)) { location.reload(); return false; }
  updateCueColors(raw.step);
  followSelectedAgent();
  draw();
  if (!$("loading").hidden) {
    $("loading").hidden = true;
    els.view3dCanvas.removeAttribute("aria-busy");
  }
  renderPanels();
  if (sandbox && sandbox.onSnapshot) sandbox.onSnapshot();
  return true;
}

// Refresh after world-changing posts. Concurrent callers share
// one transfer and request at most one trailing snapshot and ghost rebuild.
async function refreshStateNow() {
  if (refreshingState) { refreshAgain = true; return; }
  refreshingState = true;
  try {
    do {
      refreshAgain = false;
      if (await fetchState(-1) && sandbox && sandbox.refreshGhost) sandbox.refreshGhost();
    } while (refreshAgain);
  } catch (e) { els.status.textContent = "disconnected"; }
  finally { refreshingState = false; }
}

async function pollState() {
  try {
    await fetchState(version);
  } catch (e) {
    els.status.textContent = "disconnected";
  }
  setTimeout(pollState, 60);
}

function syncWorldControls(nextInfo) {
  const prevOverlay = els.overlay.value;
  els.cutY.max = String(nextInfo.shape[1] - 1); els.cutY.value = els.cutY.max;
  els.cutYReadout.textContent = `y = ${els.cutY.value} / ${els.cutY.max}`;
  $("dimensions").textContent = nextInfo.shape.join(" × ");
  document.querySelector(".view-title").hidden = !view3d.supported;
  if (view3d.supported) view3d.setInfo(nextInfo);
  els.depth.max = String(nextInfo.shape[2] - 1);
  els.depth.value = String(Math.floor(nextInfo.shape[2] / 2));
  els.depthReadout.textContent = `z = ${els.depth.value} / ${els.depth.max}`;
  els.overlay.replaceChildren(new Option("none", "none"));
  for (const name of overlayNames()) els.overlay.appendChild(new Option(name, name));
  els.overlay.value = [...els.overlay.options].some((o) => o.value === prevOverlay) ? prevOverlay : "none";
  els.seed.value = nextInfo.seed;
  els.seed.disabled = Boolean(nextInfo.replay);
}

async function reloadWorldInPlace() {
  const nextInfo = await (await fetch("/api/info", { cache: "no-store" })).json();
  if (Boolean(sandbox) !== Boolean(nextInfo.sandbox && view3d.supported)) {
    location.reload();
    return null;
  }
  info = nextInfo;
  snap = null; version = -1; selected = null;
  appliedStateSeq = ++stateSeq;
  if (energyChart) energyChart.reset();
  syncWorldControls(info);
  renderPanels();
  await Promise.all([refreshStateNow(), playbar ? playbar.pollStatus() : null]);
  return info;
}

async function init() {
  energyChart = createEnergyChart($("energy-chart"));
  playbar = createPlaybarController(
    { pause: els.pause, step: els.step, reset: els.reset, speed: els.speed, spt: els.spt, seed: els.seed,
      status: els.status, message: els.message, compileBanner: els.compileBanner, perfPanel: els.perfPanel,
      perfToggle: els.perfToggle, rates: $("rates") },
    { flushEdits: () => (sandbox && sandbox.flushEdits ? sandbox.flushEdits() : null),
      dropPendingEdits: () => (sandbox && sandbox.dropPendingEdits ? sandbox.dropPendingEdits() : null),
      refreshStateNow: () => refreshStateNow(),
      onBeforeReset: () => { selected = null; if (energyChart) energyChart.reset(); renderCell(); },
      onStatusApplied: (st) => {
        if (status && st.epoch !== status.epoch) { // A new world.
          selected = null; renderCell(); renderAgentsTable(); draw();
          if (sandbox) sandbox.onNewWorld();
        }
        status = st; renderWorld(); if (sandbox && sandbox.onStatus) sandbox.onStatus(st); } });
  wireTheme();
  wireControls();
  view3d = createView3D(els.view3dCanvas, { onPick: (hit) => { select(hit); dock.open("Metrics"); },
    onFrame: (drawMs, intervalMs) => playbar.perf.recordFrame(drawMs, intervalMs) });
  if (!view3d.supported) { els.view3dCanvas.hidden = true; els.controls3d.hidden = true; els.fallback3d.hidden = false; }
  try {
    info = await (await fetch("/api/info")).json();
  } catch (e) {
    els.status.textContent = "disconnected";
    return;
  }
  const editing = info.sandbox && view3d.supported;
  dock = createDock([...(editing ? ["Edit"] : []), "View", ...(editing ? ["Physics"] : []), "Metrics",
    ...(info.training ? ["Training"] : []), ...(editing ? ["Help"] : [])],
    () => { if (view3d && view3d.supported) view3d.resize(); });
  if (editing) {
    els.controls3d.hidden = true;
    document.querySelector(".gesture").textContent = "Right-drag to orbit · Scroll to zoom";
    sandbox = initSandbox({ info, view3d, post, getSnap: () => snap, getSelected: () => selected,
      getStatus: () => playbar.getStatus(), isPaused: () => Boolean(playbar.getStatus().paused),
      onSelect: select,
      requestDraw: draw, refreshStateNow, togglePause: () => playbar.togglePause(), perf: playbar.perf,
      playbarEl: els.playbarEl, dock });
  }
  syncWorldControls(info);
  if (info.training) initTraining(info, { onWorldChange: reloadWorldInPlace });
  pollState();
}

init();
