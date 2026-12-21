// Wires the playbar elements to the optimistic control state and status polling.
// Dynamic text uses textContent only, as in the main viewer entry point.
import { createControlState, createPerfMonitor, fmt, isStalePoll,
  shouldDropQueuedEdits, shouldFlushEdits } from "./playbar.js";

const FRESH_ACTIONS = ["edit", "undo", "redo", "restore", "preset", "reset",
  "spawn_agent", "remove_agent", "clear_agents"];

function createControllerState(els, deps) {
  return { els, deps, control: createControlState(null), perf: createPerfMonitor(), controlSeq: 0 };
}

function renderCompile(state, st) {
  const banner = state.els.compileBanner;
  if (!banner) return;
  const compileState = st && st.compile_state;
  if (compileState === "warming" || compileState === "compiling") {
    const label = st.compile_label ? ` ${st.compile_label}` : "";
    const elapsed = st.compile_elapsed_s === null || st.compile_elapsed_s === undefined
      ? "" : ` · ${fmt(st.compile_elapsed_s, 1)} s`;
    banner.textContent = `Compiling${label}${elapsed}…`;
    banner.hidden = false;
  } else banner.hidden = true;
}

function renderPerf(state) {
  const panel = state.els.perfPanel;
  if (!panel || panel.hidden) return;
  const s = state.perf.summary();
  panel.textContent =
    `frame p50 ${fmt(s.frameP50, 1)} ms · frame p95 ${fmt(s.frameP95, 1)} ms · draw p95 ${fmt(s.drawP95, 1)} ms · ` +
    `edit p50 ${fmt(s.editP50, 0)} ms · edit p95 ${fmt(s.editP95, 0)} ms · ` +
    `step ${fmt(s.stepMs, 1)} ms · samples ${s.samples}`;
}

// The header keeps the state and the step. The other rates go to the Metrics page.
function renderRates(els, st) {
  if (!els.rates) return;
  const rows = [["Tick", String(st.tick)], ["Speed", `${fmt(st.steps_per_sec, 0)} steps/s`]];
  if (st.last_step_ms != null) rows.push(["Step time", `${fmt(st.last_step_ms, 1)} ms`]);
  if (st.device) rows.push(["Device", String(st.device).toUpperCase()]);
  els.rates.replaceChildren(...rows.flatMap(([name, text]) => {
    const label = document.createElement("span"), value = document.createElement("b");
    label.textContent = name;
    value.textContent = text;
    return [label, value];
  }));
}

function renderStatus(state) {
  const { els, control } = state;
  const st = control.getStatus();
  if (els.status) {
    els.status.replaceChildren();
    const phase = document.createElement("strong");
    phase.textContent = st.paused && st.step === st.episode_steps ? "Episode ended" : st.status;
    phase.className = st.paused ? "paused" : "active";
    els.status.appendChild(phase);
    const step = document.createElement("span");
    step.textContent = `Step ${st.step}` + (st.episode_steps ? ` of ${st.episode_steps}` : "");
    els.status.appendChild(step);
    if (st.error !== null && st.error !== undefined) {
      const err = document.createElement("span");
      err.className = "err"; err.textContent = ` · ${String(st.error)}`;
      els.status.appendChild(err);
    }
  }
  if (els.pause) {
    els.pause.textContent = st.paused ? "Resume" : "Pause";
    els.pause.setAttribute("aria-pressed", String(Boolean(st.paused)));
    els.pause.classList.toggle("is-paused", Boolean(st.paused));
  }
  for (const [selectEl, value] of [[els.speed, st.max_tps], [els.spt, st.steps_per_tick]]) {
    if (selectEl && document.activeElement !== selectEl && value !== null && value !== undefined &&
        [...selectEl.options].some((o) => o.value === String(value))) selectEl.value = String(value);
  }
  renderRates(els, st);
  renderCompile(state, st);
  renderPerf(state);
}

function notifyStatus(state) {
  if (state.deps.onStatusApplied) state.deps.onStatusApplied(state.control.getStatus());
}

function recordStep(state, st) {
  if (st && st.last_step_ms !== null && st.last_step_ms !== undefined)
    state.perf.recordStepMs(Number(st.last_step_ms));
}

function onPollStatus(state, st, sentSeq) {
  if (!st || isStalePoll(sentSeq, state.controlSeq)) return false;
  recordStep(state, st);
  const applied = state.control.adoptPoll(st);
  renderCompile(state, state.control.getStatus());
  if (applied) { renderStatus(state); notifyStatus(state); }
  return applied;
}

function rollbackOptimistic(state, optimistic) {
  if (!optimistic) return;
  state.control.rollback(optimistic.seq);
  renderStatus(state);
  notifyStatus(state);
}

async function postControl(state, body) {
  const { els, deps, control } = state;
  state.controlSeq += 1;
  const isEdit = Boolean(body) && body.action === "edit";
  const optimistic = isEdit ? null : control.applyOptimistic(body);
  if (!isEdit) { renderStatus(state); notifyStatus(state); }
  try {
    if (shouldDropQueuedEdits(body.action) && deps.dropPendingEdits) deps.dropPendingEdits();
    if (shouldFlushEdits(body.action) && deps.flushEdits) await deps.flushEdits();
    const r = await fetch("/api/control", { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => null);
    if (!r.ok) {
      rollbackOptimistic(state, optimistic);
      if (els.message) els.message.textContent = (j && j.error) || "request failed";
      return;
    }
    if (els.message) els.message.textContent = "";
    recordStep(state, j);
    if (optimistic) {
      if (control.reconcile(optimistic.seq, j && j.status !== undefined ? j : {})) {
        renderStatus(state); notifyStatus(state);
      }
    } else if (j && typeof j === "object" && ("paused" in j || "step" in j)) {
      if (control.adoptPoll(j)) { renderStatus(state); notifyStatus(state); }
    }
    if (FRESH_ACTIONS.includes(body.action) && deps.refreshStateNow) void deps.refreshStateNow();
  } catch (e) {
    rollbackOptimistic(state, optimistic);
    if (els.message) els.message.textContent = `request failed: ${e}`;
  }
}

function togglePause(state) {
  return postControl(state, { action: state.control.getStatus().paused ? "resume" : "pause" });
}

function onResetClick(state) {
  const { els, deps } = state;
  const text = els.seed ? els.seed.value.trim() : "", seed = Number(text);
  if (!/^\d+$/.test(text) || !Number.isSafeInteger(seed) || seed < 0 || seed > 4294967295) {
    if (els.message) els.message.textContent = "Seed must be an integer from 0 to 4294967295.";
    return;
  }
  if (els.message) els.message.textContent = "";
  if (deps.onBeforeReset) deps.onBeforeReset();
  void postControl(state, { action: "reset", seed });
}

function wirePlaybarButtons(state) {
  const { els } = state;
  if (els.pause) els.pause.addEventListener("click", () => { void togglePause(state); });
  if (els.step) els.step.addEventListener("click", () => { void postControl(state, { action: "step" }); });
  const postSpeed = () => void postControl(state,
    { action: "set", steps_per_tick: Number(els.spt.value), max_tps: Number(els.speed.value) });
  if (els.speed) els.speed.addEventListener("change", postSpeed);
  if (els.spt) els.spt.addEventListener("change", postSpeed);
  if (els.reset) els.reset.addEventListener("click", () => onResetClick(state));
  if (els.perfToggle && els.perfPanel) els.perfToggle.addEventListener("click", () => {
    els.perfPanel.hidden = !els.perfPanel.hidden;
    els.perfToggle.setAttribute("aria-expanded", String(!els.perfPanel.hidden));
    renderPerf(state);
  });
}

async function pollStatusOnce(state, schedule = true) {
  const sentSeq = state.controlSeq;
  try {
    onPollStatus(state, await (await fetch("/api/status")).json(), sentSeq);
  } catch (e) { if (state.els.status) state.els.status.textContent = "disconnected"; }
  if (!schedule || state.deps.autoPoll === false) return;
  const st = state.control.getStatus();
  const delay = st.compile_state === "warming" || st.compile_state === "compiling" ? 200 : 500;
  setTimeout(() => { void pollStatusOnce(state); }, delay);
}

export function createPlaybarController(els, deps = {}) {
  const state = createControllerState(els, deps);
  const recordFrame = state.perf.recordFrame;
  state.perf.recordFrame = (drawMs, intervalMs) => { recordFrame(drawMs, intervalMs); renderPerf(state); };
  wirePlaybarButtons(state);
  if (deps.autoPoll !== false) void pollStatusOnce(state);
  return {
    post: (body) => postControl(state, body),
    togglePause: () => togglePause(state),
    onPollStatus: (st, sentSeq) => onPollStatus(state, st, sentSeq),
    onCompileHint: (st) => renderCompile(state, st || state.control.getStatus()),
    pollStatus: () => pollStatusOnce(state, false),
    getStatus: () => state.control.getStatus(),
    getControlSeq: () => state.controlSeq,
    perf: state.perf,
  };
}
