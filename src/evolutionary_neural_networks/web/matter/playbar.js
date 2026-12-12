// Bottom playbar: optimistic playback controls, status and compile
// rendering, and the in-page performance monitor. The pure helpers are
// DOM-free so Node tests can import them; createPlaybarController wires
// the live page elements. Dynamic text uses textContent only.
export function shouldFlushEdits(action) {
  return !["pause", "resume", "set", "edit", "reset"].includes(action);
}
export function shouldDropQueuedEdits(action) { return action === "reset"; }
export function percentile(values, p) {
  if (!values || !values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const at = (Math.min(100, Math.max(0, p)) / 100) * (sorted.length - 1);
  const lo = Math.floor(at), hi = Math.ceil(at);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
}
export function createPerfMonitor(maxSamples = 120) {
  const frames = [], draws = [], edits = [];
  let stepMs = null;
  function push(arr, value) {
    if (!Number.isFinite(value)) return;
    arr.push(value);
    if (arr.length > maxSamples) arr.shift();
  }
  return {
    recordFrame(drawMs, intervalMs) { push(frames, intervalMs); push(draws, drawMs); },
    recordEditMs(ms) { push(edits, ms); },
    recordStepMs(ms) { if (Number.isFinite(ms)) stepMs = ms; },
    summary() {
      return { frameP50: percentile(frames, 50), frameP95: percentile(frames, 95), drawP95: percentile(draws, 95),
        editP50: percentile(edits, 50), editP95: percentile(edits, 95), stepMs, samples: frames.length };
    },
  };
}
export function createControlState(initialStatus = null) {
  let current = initialStatus ? { ...initialStatus } : {};
  let seq = 0, pendingSeq = null, pendingPrev = null;
  function applyOptimistic(cmd) {
    const action = cmd && cmd.action, prev = { ...current }, next = { ...current };
    if (action === "pause") { next.paused = true; next.status = "paused"; }
    else if (action === "resume") {
      next.paused = false;
      const compiled = next.compiled !== undefined ? Boolean(next.compiled)
        : next.compile_state !== "warming" && next.compile_state !== "compiling";
      next.status = compiled ? "running" : "compiling";
    } else if (action === "reset") { next.step = 0; next.tick = 0; }
    else if (action === "set") {
      for (const key of ["max_tps", "steps_per_tick", "physics_ticks"])
        if (cmd[key] !== undefined) next[key] = cmd[key];
    }
    seq += 1; pendingSeq = seq; pendingPrev = prev; current = next;
    return { seq, prev, next: { ...next } };
  }
  function reconcile(forSeq, serverStatus) {
    if (forSeq !== pendingSeq || !serverStatus) return false;
    current = { ...current, ...serverStatus };
    pendingSeq = null; pendingPrev = null;
    return true;
  }
  function rollback(forSeq) {
    if (forSeq === pendingSeq && pendingPrev) { current = { ...pendingPrev }; pendingSeq = null; pendingPrev = null; }
    return { ...current };
  }
  function adoptPoll(serverStatus) {
    if (pendingSeq !== null || !serverStatus) return false;
    current = { ...current, ...serverStatus };
    return true;
  }
  return { applyOptimistic, reconcile, rollback, adoptPoll, getStatus: () => ({ ...current }) };
}
function fmt(x, digits = 2) {
  return x === null || x === undefined || !Number.isFinite(Number(x)) ? "–" : Number(x).toFixed(digits);
}
const FRESH_ACTIONS = ["edit", "undo", "redo", "restore", "preset", "reset",
  "spawn_agent", "remove_agent", "clear_agents"];
export function createPlaybarController(els, deps = {}) {
  const control = createControlState(null), perf = createPerfMonitor();
  function renderCompile(st) {
    if (!els.compileBanner) return;
    const state = st && st.compile_state;
    if (state === "warming" || state === "compiling") {
      const label = st.compile_label ? ` ${st.compile_label}` : "";
      const elapsed = st.compile_elapsed_s === null || st.compile_elapsed_s === undefined
        ? "" : ` · ${fmt(st.compile_elapsed_s, 1)} s`;
      els.compileBanner.textContent = `Compiling${label}${elapsed}…`;
      els.compileBanner.hidden = false;
    } else els.compileBanner.hidden = true;
  }
  function renderPerf() {
    if (!els.perfPanel || els.perfPanel.hidden) return;
    const s = perf.summary();
    els.perfPanel.textContent =
      `frame p50 ${fmt(s.frameP50, 1)} ms · frame p95 ${fmt(s.frameP95, 1)} ms · draw p95 ${fmt(s.drawP95, 1)} ms · ` +
      `edit p50 ${fmt(s.editP50, 0)} ms · edit p95 ${fmt(s.editP95, 0)} ms · ` +
      `step ${fmt(s.stepMs, 1)} ms · samples ${s.samples}`;
  }
  const recordFrame = perf.recordFrame;
  perf.recordFrame = (drawMs, intervalMs) => { recordFrame(drawMs, intervalMs); renderPerf(); };
  function renderStatus() {
    const st = control.getStatus();
    if (els.status) {
      els.status.replaceChildren();
      let text = `${st.status} · step ${st.step} · tick ${st.tick} · ${fmt(st.steps_per_sec, 0)} steps/s`;
      if (st.device) text += ` · ${st.device}`;
      if (st.last_step_ms !== null && st.last_step_ms !== undefined) text += ` · step ms ${fmt(st.last_step_ms, 1)}`;
      els.status.appendChild(document.createTextNode(text));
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
    renderCompile(st);
    renderPerf();
  }
  function notify() { if (deps.onStatusApplied) deps.onStatusApplied(control.getStatus()); }
  function recordStep(st) {
    if (st && st.last_step_ms !== null && st.last_step_ms !== undefined) perf.recordStepMs(Number(st.last_step_ms));
  }
  function onPollStatus(st) {
    if (!st) return false;
    recordStep(st);
    const applied = control.adoptPoll(st);
    renderCompile(control.getStatus());
    if (applied) { renderStatus(); notify(); }
    return applied;
  }
  function onCompileHint(st) { renderCompile(st || control.getStatus()); }
  async function post(body) {
    const { seq } = control.applyOptimistic(body);
    renderStatus(); notify();
    try {
      if (shouldDropQueuedEdits(body.action) && deps.dropPendingEdits) deps.dropPendingEdits();
      if (shouldFlushEdits(body.action) && deps.flushEdits) await deps.flushEdits();
      const r = await fetch("/api/control", { method: "POST",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const j = await r.json().catch(() => null);
      if (!r.ok) {
        control.rollback(seq); renderStatus(); notify();
        if (els.message) els.message.textContent = (j && j.error) || "request failed";
        return;
      }
      if (els.message) els.message.textContent = "";
      recordStep(j);
      if (control.reconcile(seq, j && j.status !== undefined ? j : {})) { renderStatus(); notify(); }
      if (FRESH_ACTIONS.includes(body.action) && deps.refreshStateNow) void deps.refreshStateNow();
    } catch (e) {
      control.rollback(seq); renderStatus(); notify();
      if (els.message) els.message.textContent = `request failed: ${e}`;
    }
  }
  function togglePause() { return post({ action: control.getStatus().paused ? "resume" : "pause" }); }
  if (els.pause) els.pause.addEventListener("click", () => { void togglePause(); });
  if (els.step) els.step.addEventListener("click", () => { void post({ action: "step" }); });
  function postSpeed() {
    void post({ action: "set", steps_per_tick: Number(els.spt.value), max_tps: Number(els.speed.value) });
  }
  if (els.speed) els.speed.addEventListener("change", postSpeed);
  if (els.spt) els.spt.addEventListener("change", postSpeed);
  if (els.reset) els.reset.addEventListener("click", () => {
    const text = els.seed ? els.seed.value.trim() : "", seed = Number(text);
    if (!/^\d+$/.test(text) || !Number.isSafeInteger(seed) || seed < 0 || seed > 4294967295) {
      if (els.message) els.message.textContent = "Seed must be an integer from 0 to 4294967295.";
      return;
    }
    if (els.message) els.message.textContent = "";
    if (deps.onBeforeReset) deps.onBeforeReset();
    void post({ action: "reset", seed });
  });
  if (els.perfToggle && els.perfPanel) els.perfToggle.addEventListener("click", () => {
    els.perfPanel.hidden = !els.perfPanel.hidden;
    els.perfToggle.setAttribute("aria-expanded", String(!els.perfPanel.hidden));
    renderPerf();
  });
  async function pollStatus() {
    try { onPollStatus(await (await fetch("/api/status")).json()); }
    catch (e) { if (els.status) els.status.textContent = "disconnected"; }
    const st = control.getStatus();
    const delay = st.compile_state === "warming" || st.compile_state === "compiling" ? 200 : 500;
    setTimeout(() => { void pollStatus(); }, delay);
  }
  void pollStatus();
  return { post, togglePause, onPollStatus, onCompileHint, getStatus: () => control.getStatus(), perf };
}
