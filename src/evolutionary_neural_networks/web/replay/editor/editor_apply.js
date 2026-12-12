// Editor apply for the slice-1 world editor: sends the queued edits to the branch API
// (create a branch, or re-run the current branch with them) and switches the view to
// the branch result, dispatching "enn:branch-ready" on the canvas either way.
import { hasNestedArrays, setStatus, pauseForEdit } from "./editor_state.js";
import { refresh, showBranch } from "./editor_panel.js";
import { drawPreview } from "./editor_overlay.js";

export async function fetchBranchData(s, encRun, id) {
  const { apiFn } = s;
  try {
    const state = await apiFn(`/api/runs/${encRun}/branches/${encodeURIComponent(id)}/state`);
    if (state && hasNestedArrays(state.arrays || state.data)) return state;
  } catch (_) { /* fall through to the data endpoints */ }
  const paths = [
    `/api/runs/${encRun}/branches/${encodeURIComponent(id)}/data`,
    `/api/runs/${encRun}/replays/${encodeURIComponent(id)}/data`,
  ];
  for (const p of paths) {
    try {
      const payload = await apiFn(p);
      if (payload && hasNestedArrays(payload.arrays || payload.data)) return payload;
    } catch (_) { /* try the next shape */ }
  }
  return null;
}

async function sendQueuedEdits(s, encRun, edits) {
  const { apiFn, host, queue, seedInput } = s;
  let id = "";
  let state = null;
    if (s.currentBranchId) {
      const p = `/api/runs/${encRun}/branches/${encodeURIComponent(s.currentBranchId)}/control`;
      const resp = await apiFn(p, { action: "apply_edits", edits });
      id = (resp && resp.id) || s.currentBranchId;
      state = (resp && resp.state) || null;
    } else {
      const name = ((host.replayName && host.replayName()) || "").split("/").pop();
      if (!name) throw new Error("no replay is loaded, so there is nothing to branch from");
      const seed = Number(seedInput.value);
      if (!Number.isInteger(seed) || seed < 0) throw new Error("the branch seed must be a whole number, 0 or more");
      const p = `/api/runs/${encRun}/replays/${encodeURIComponent(name)}/branch`;
      const resp = await apiFn(p, { step: queue.minStep(), seed, edits });
      id = (resp && resp.id) || "";
      if (!id) throw new Error("branch creation returned no branch id");
    }
    if (!state) {
      try {
        state = await apiFn(`/api/runs/${encRun}/branches/${encodeURIComponent(id)}/state`);
      } catch (_) {
        state = null;
      }
    }
  return { id, state };
}

async function finishApply(s, encRun, id, state, sent) {
  const { host, queue, canvas, announce } = s;
  queue.clear();
  s.currentBranchId = id;
    s.pendingAgent = null;
    showBranch(s, state || { id });
    let payload = null;
    if (host.loadBranchData) {
      try {
        payload = await host.loadBranchData(id, state);
      } catch (_) {
        payload = null;
      }
    }
    if (!payload) payload = await fetchBranchData(s, encRun, id);
    const switched = Boolean(payload && host.applyReplay);
    if (switched) host.applyReplay(payload, id);
    canvas.dispatchEvent(new CustomEvent("enn:branch-ready", { detail: { id, state, payload }, bubbles: true }));
    if (switched) {
      setStatus(s, `Applied ${sent} edit${sent === 1 ? "" : "s"}. Showing branch ${id}.`);
      announce(`Branch ${id} applied; showing the branch result.`);
    } else {
      setStatus(s, 
        `Applied ${sent} edit${sent === 1 ? "" : "s"} as branch ${id}. `
        + "Its recording is not loaded yet (no branch data route answered).",
      );
      announce(`Branch ${id} created from ${sent} edits.`);
    }
}

export async function applyEdits(s) {
  if (s.applying || !s.queue.length) return;
  s.applying = true;
  refresh(s);
  const encRun = encodeURIComponent(s.host.runName || "");
  const sent = s.queue.length;
  try {
    pauseForEdit(s);
    if (!s.currentBranchId) s.parentReplay = s.replay() || s.parentReplay;
    const edits = s.queue.toJSON();
    const { id, state } = await sendQueuedEdits(s, encRun, edits);
    await finishApply(s, encRun, id, state, sent);
  } catch (e) {
    setStatus(s, `Could not apply the edits (${e.message}). They are still queued.`);
    s.announce(`Could not apply edits: ${e.message}`, true);
  } finally {
    s.applying = false;
    refresh(s);
    drawPreview(s);
  }
}
