// Bottom playbar pure helpers: optimistic control state, poll
// staleness, and the in-page performance monitor. The helpers are
// DOM-free so Node tests can import them; createPlaybarController
// lives in playbar_controller.js and is re-exported here.
export function statusText(st) {
  const limit = st.episode_steps ?? null; // Null when the world has no episode limit.
  const ended = limit !== null && st.paused && st.step >= limit;
  return { phase: ended ? "Episode ended" : st.status,
    step: `Step ${st.step}` + (limit !== null && st.step <= limit ? ` of ${limit}` : "") };
}

export function shouldFlushEdits(action) {
  return !["pause", "resume", "set", "edit", "reset"].includes(action);
}
export function shouldDropQueuedEdits(action) { return action === "reset"; }
export function isStalePoll(sentSeq, currentSeq) {
  return sentSeq !== undefined && sentSeq !== currentSeq;
}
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
    if (action === "edit") return { seq, prev, next: { ...next } };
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
export function fmt(x, digits = 2) {
  return x === null || x === undefined || !Number.isFinite(Number(x)) ? "–" : Number(x).toFixed(digits);
}
export { createPlaybarController } from "./playbar_controller.js";
