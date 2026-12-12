// Matter viewer entry point: polling, control posts, DOM updates, keyboard
// shortcuts, and pointer mapping. All dynamic text goes through textContent
// or createTextNode; no HTML strings are built.
import { decodeSnapshot, dequantize, materialAt, topAt } from "./decode.js";
import { FACING_LABELS, drawSideView, drawTopView } from "./canvas.js";
import { createView3D } from "./view3d.js";
import { initSandbox } from "./sandbox_ui.js";

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), pause: $("pause"), step: $("step"), speed: $("speed"), spt: $("spt"), seed: $("seed"),
  reset: $("reset"), theme: $("theme"), message: $("message"), view3dCanvas: $("view3d"),
  fallback3d: $("fallback3d"), controls3d: $("controls3d"), shell: $("show-shell"), cutY: $("cut-y"),
  cutYReadout: $("cut-y-readout"), cutZSlice: $("cut-z-slice"), reset3d: $("reset-3d"), depth: $("depth"),
  depthReadout: $("depth-readout"), overlay: $("overlay"), overlayScale: $("overlay-scale"), side: $("side"),
  top: $("top"), cellInfo: $("cell-info"), agentInfo: $("agent-info"), world: $("world"), agents: $("agents"),
};

let info = null, snap = null, version = -1, status = null, view3d = null, sandbox = null;
let statusRefreshTimer = null, refreshingState = false, refreshAgain = false, stateSeq = 0, appliedStateSeq = 0;
let selected = null; // {x, y, z} or null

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
  const maxZ = info.shape[2] - 1, clamped = Math.min(maxZ, Math.max(0, z));
  els.depth.value = String(clamped); els.depthReadout.textContent = `z = ${clamped} / ${maxZ}`;
  draw();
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

function renderStatus() {
  if (!status) return;
  els.status.replaceChildren();
  els.status.appendChild(document.createTextNode(
    `${status.status} · step ${status.step} · tick ${status.tick} · ${fmt(status.steps_per_sec, 0)} steps/s`));
  if (status.error !== null && status.error !== undefined) {
    els.status.appendChild(makeEl("span", "err", ` · ${String(status.error)}`));
  }
  els.pause.textContent = status.paused ? "Resume" : "Pause";
  for (const [selectEl, value] of [[els.speed, status.max_tps], [els.spt, status.steps_per_tick]]) {
    if (document.activeElement !== selectEl && value !== null && value !== undefined) {
      if ([...selectEl.options].some((o) => o.value === String(value))) selectEl.value = String(value);
    }
  }
}

function renderOverlayScale() {
  const name = els.overlay.value;
  const layer = name && snap ? snap.overlays[name] : null;
  if (!layer) { els.overlayScale.textContent = ""; return; }
  const range = layer.range || layer;
  const unit = name === "temp" ? " °C" : "";
  els.overlayScale.textContent = `${fmt(range.lo, 2)}${unit} → ${fmt(range.hi, 2)}${unit}`;
}

function agentAtCell(cell) { return snap && cell ? snap.agents.find((a) => a.x === cell.x && a.y === cell.y && a.z === cell.z) || null : null; }

function renderCell() {
  els.cellInfo.replaceChildren();
  els.agentInfo.replaceChildren();
  if (!snap || !selected) {
    els.cellInfo.className = "muted";
    els.cellInfo.textContent = "Click a cell in either view.";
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

  const agent = agentAtCell(selected);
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
  for (const agent of snap.agents) {
    const row = document.createElement("tr");
    if (selected && agent.x === selected.x && agent.y === selected.y && agent.z === selected.z) {
      row.className = "selected";
    }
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
    row.addEventListener("click", () => { selected = { x: agent.x, y: agent.y, z: agent.z }; setZ(agent.z); renderCell(); renderAgentsTable(); });
    els.agents.appendChild(row);
  }
}

function renderPanels() {
  renderCell();
  renderWorld();
  renderAgentsTable();
  renderOverlayScale();
}

async function post(body) {
  // Every non-edit command observes all earlier pointer edits, even during the batching window.
  if (sandbox && body.action !== "edit" && sandbox.flushEdits) await sandbox.flushEdits();
  try {
    const r = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const j = await r.json().catch(() => null);
    if (!r.ok) {
      els.message.textContent = (j && j.error) || "request failed";
      return;
    }
    els.message.textContent = "";
    if (j && j.status !== undefined) {
      status = j;
      renderStatus();
    }
    // Synchronous world changes refresh now; queued ticks/resets still arrive through the poller.
    const fresh = ["edit", "undo", "redo", "restore", "preset", "reset", "spawn_agent", "remove_agent", "clear_agents"];
    if (fresh.includes(body.action)) void refreshStateNow();
    if (body.action !== "edit" && statusRefreshTimer === null)
      statusRefreshTimer = setTimeout(() => { statusRefreshTimer = null; refreshStatus(); }, 150);
  } catch (e) {
    els.message.textContent = `request failed: ${e}`;
  }
}

function togglePause() { post({ action: status && status.paused ? "resume" : "pause" }); }

function postSpeed() {
  post({
    action: "set",
    steps_per_tick: Number(els.spt.value),
    max_tps: Number(els.speed.value),
  });
}

function cellFromEvent(ev, canvas, sizeX, sizeY) {
  const rect = canvas.getBoundingClientRect();
  const col = Math.floor((ev.clientX - rect.left) / rect.width * sizeX), row = Math.floor((ev.clientY - rect.top) / rect.height * sizeY);
  if (col < 0 || row < 0 || col >= sizeX || row >= sizeY) return null;
  return { col, row };
}

function wireControls() {
  els.pause.addEventListener("click", togglePause);
  els.step.addEventListener("click", () => post({ action: "step" }));
  els.speed.addEventListener("change", postSpeed);
  els.spt.addEventListener("change", postSpeed);
  els.reset.addEventListener("click", () => {
    const text = els.seed.value.trim();
    const seed = Number(text);
    if (!/^\d+$/.test(text) || !Number.isSafeInteger(seed) || seed < 0 || seed > 4294967295) {
      els.message.textContent = "Seed must be an integer from 0 to 4294967295.";
      return;
    }
    els.message.textContent = "";
    selected = null;
    renderCell();
    post({ action: "reset", seed });
  });
  els.theme.addEventListener("click", () => {
    const effective = effectiveTheme();
    document.documentElement.dataset.theme = effective === "dark" ? "light" : "dark";
    els.theme.textContent = `Theme: ${document.documentElement.dataset.theme}`;
    draw();
  });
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
    selected = { x: cell.col, y: sizeY - 1 - cell.row, z: currentZ() };
    draw();
    renderCell();
    renderAgentsTable();
  });
  els.top.addEventListener("click", (ev) => {
    if (!snap || !info) return;
    const [sizeX, , sizeZ] = snap.shape;
    const cell = cellFromEvent(ev, els.top, sizeX, sizeZ);
    if (!cell) return;
    const top = topAt(snap, cell.col, cell.row);
    selected = { x: cell.col, y: top.topY, z: cell.row };
    setZ(cell.row);
    renderCell();
    renderAgentsTable();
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
  return set === "light" || set === "dark" ? set : window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

async function refreshStatus() {
  try {
    status = await (await fetch("/api/status")).json();
    renderStatus();
    renderWorld();
  } catch (e) {
    els.status.textContent = "disconnected";
  }
}

async function pollStatus() { await refreshStatus(); setTimeout(pollStatus, 500); }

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
  draw();
  renderPanels();
  return true;
}

// Refresh after world-changing posts (mail 241). Concurrent callers share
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

async function init() {
  wireControls();
  view3d = createView3D(els.view3dCanvas, { onPick: (x, y, z) => { selected = { x, y, z }; setZ(z); renderCell(); renderAgentsTable(); } });
  if (!view3d.supported) { els.view3dCanvas.hidden = true; els.controls3d.hidden = true; els.fallback3d.hidden = false; }
  els.theme.textContent = `Theme: ${effectiveTheme()}`;
  try {
    info = await (await fetch("/api/info")).json();
  } catch (e) {
    els.status.textContent = "disconnected";
    return;
  }
  els.cutY.max = String(info.shape[1] - 1); els.cutY.value = els.cutY.max;
  els.cutYReadout.textContent = `y = ${els.cutY.value} / ${els.cutY.max}`;
  if (view3d.supported) view3d.setInfo(info);
  if (info.sandbox && view3d.supported) {
    sandbox = initSandbox({ info, view3d, post, getSnap: () => snap, getSelected: () => selected, getStatus: () => status,
      isPaused: () => Boolean(status && status.paused), onSelect: (x, y, z) => { selected = { x, y, z }; setZ(z); renderCell(); renderAgentsTable(); }, requestDraw: draw });
  }
  els.depth.max = String(info.shape[2] - 1);
  setZ(Math.floor(info.shape[2] / 2));
  els.overlay.appendChild(new Option("none", "none"));
  for (const name of overlayNames()) els.overlay.appendChild(new Option(name, name));
  els.seed.value = info.seed;
  pollState(); pollStatus();
}

init();
