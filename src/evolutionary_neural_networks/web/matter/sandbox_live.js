// Live pending-edit preview wiring: merges queued edits and the hover
// ghost into view3d and syncs the ticks select with the server status.
// The committed batch ghost stays until the first snapshot after commit.
import { expandEditCells, mergeGhostBuffers, packPendingInstances } from "./sandbox_live_preview.js";

export { expandEditCells, mergeGhostBuffers, packPendingInstances };

const nowMs = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

export function syncTicksSelect(select, value) {
  if (!select || value === null || value === undefined) return false;
  const text = String(value);
  const options = select.options ? [...select.options] : [];
  if (!options.some((option) => String(option.value) === text)) {
    const option = typeof Option !== "undefined" ? new Option(text, text)
      : { value: text, textContent: text, label: text };
    if (typeof select.appendChild === "function") select.appendChild(option);
    else if (Array.isArray(select.options)) select.options.push(option);
    else return false;
  }
  select.value = text;
  return true;
}

function resolveInfo(ctx) {
  if (typeof ctx.info === "function") return ctx.info();
  if (ctx.info) return ctx.info;
  return typeof ctx.getInfo === "function" ? ctx.getInfo() : null;
}

function resolveShape(ctx) {
  const info = resolveInfo(ctx);
  const snap = typeof ctx.getSnap === "function" ? ctx.getSnap()
    : typeof ctx.snap === "function" ? ctx.snap() : null;
  return (info && info.shape) || (snap && snap.shape) || ctx.shape || null;
}

function renderGhost(state) {
  if (typeof state.baseView.setGhost !== "function") return;
  const edits = state.ctx.editQueue && typeof state.ctx.editQueue.activeEdits === "function"
    ? state.ctx.editQueue.activeEdits() : [];
  const pending = packPendingInstances(edits, resolveInfo(state.ctx), resolveShape(state.ctx));
  state.baseView.setGhost(mergeGhostBuffers(mergeGhostBuffers(state.hover, pending), state.committed));
}

function commitBatch(state, edits) {
  if (state.commitAt === null) state.commitAt = nowMs();
  if (edits && edits.length)
    state.committed = packPendingInstances(edits, resolveInfo(state.ctx), resolveShape(state.ctx));
  renderGhost(state);
}

function applySnapshot(state) {
  if (state.commitAt !== null) {
    const perf = state.ctx.perf || state.ctx.perfMonitor;
    if (perf && typeof perf.recordEditMs === "function") perf.recordEditMs(nowMs() - state.commitAt);
    state.commitAt = null;
  }
  state.committed = new Float32Array(0);
  renderGhost(state);
}

function applyStatus(state, status) {
  const next = status || (typeof state.ctx.getStatus === "function" ? state.ctx.getStatus() : null);
  if (next) state.lastStatus = next;
  if (state.ticksSelect && state.lastStatus) syncTicksSelect(state.ticksSelect, state.lastStatus.physics_ticks);
  if (state.ticksHint) {
    const device = (state.lastStatus && state.lastStatus.device) || (resolveInfo(state.ctx) || {}).device;
    state.ticksHint.textContent = device === "cpu" ? "CPU: more ticks = slower steps" : "";
  }
  return state.lastStatus;
}

function mountTicksSelect(state) {
  const host = state.ctx.playbarEl;
  if (!host || typeof document === "undefined") return;
  const wrap = document.createElement("span");
  wrap.className = "sb-ticks";
  const label = document.createElement("label");
  label.textContent = "Ticks/step ";
  state.ticksSelect = document.createElement("select");
  state.ticksSelect.setAttribute("aria-label", "Physics ticks per step");
  for (const n of [1, 2, 4]) state.ticksSelect.appendChild(new Option(String(n), String(n)));
  state.ticksSelect.addEventListener("change", () => {
    if (typeof state.ctx.post === "function")
      state.ctx.post({ action: "set", physics_ticks: Number(state.ticksSelect.value) });
  });
  label.appendChild(state.ticksSelect);
  wrap.appendChild(label);
  state.ticksHint = document.createElement("span");
  state.ticksHint.className = "sb-ticks-hint";
  wrap.appendChild(state.ticksHint);
  host.appendChild(wrap);
}

function makeLiveState(ctx) {
  const state = { ctx, baseView: ctx.view3d || {}, hover: new Float32Array(0),
    committed: new Float32Array(0), commitAt: null, lastStatus: null, ticksSelect: null, ticksHint: null,
    view3d: null };
  state.view3d = { ...state.baseView, setGhost(packed) {
    state.hover = packed || new Float32Array(0); renderGhost(state); } };
  return state;
}

export function createSandboxLive(ctx) {
  const state = makeLiveState(ctx);
  mountTicksSelect(state);
  applyStatus(state, null);
  return {
    view3d: state.view3d,
    refreshGhost: () => renderGhost(state),
    onChange: () => renderGhost(state),
    onBatchCommitted: (_ms, edits) => commitBatch(state, edits),
    onStatus: (status) => applyStatus(state, status),
    onSnapshot: () => applySnapshot(state),
  };
}
