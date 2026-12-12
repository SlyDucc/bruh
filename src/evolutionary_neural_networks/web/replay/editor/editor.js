// The world editor toolbar for the arena replay (ADR 0008 section 6, slice 1): food and erase
// brushes, the agent tools (move, delete, set energy, add by genome rank), and the ablation
// panel, mounted to the left of the replay map. Edits queue at the current step while paused
// (pause-to-edit), with brush preview, undo/redo, and an edit list; Apply sends the queue to
// the branch API and switches the view to the branch result. There is no manual agent
// steering: the brains always choose agent actions; the editor only queues world edits.
//
// Host adapter (the replay view passes this in; see mount.js for the replay-view wiring):
//   canvas          the map canvas element (required)
//   container       optional element to put the toolbar in (default: wraps the canvas, toolbar left of it)
//   getReplay()     the normalized replay ({mapW, mapH, agents, arrays, meta}) or null
//   getStep()       current step number
//   isPlaying()     playback state; pause() is called before any edit queues
//   pause()         pause playback
//   togglePlay()    play/pause toggle (used for Space only when handlesKeys is false)
//   setSelected(a)  select an agent in the host view (optional)
//   getSelected()   selected agent (optional)
//   runName         run name for the API paths
//   replayName()    current replay file name (the branch parent)
//   getSeed()       default branch seed (optional)
//   getBranchId()   current branch id when the view already shows a branch (optional)
//   handlesKeys     true when the host already handles Space and arrow keys
//   sharedQueue     optional EditQueue shared with other tools mounted in the same editor
//                   (mount.js passes one queue for slice-1 and terrain edits alike)
//   onQueueChange() optional: called at the end of refresh() so a co-mounted toolset can
//                   redraw its preview and list from the shared queue
//   loadBranchData(id, state)  optional: fetch a branch recording payload {meta, arrays}
//   applyReplay(payload, id)   optional: switch the host view to that recording
//   api(path, body) optional fetch wrapper (default: ../../api.js)
//   announce(msg, err) optional toast (default: dom.js toast)
//
// All page text goes in with textContent; nothing here uses innerHTML. A successful apply
// also dispatches an "enn:branch-ready" CustomEvent (detail {id, state, payload}) on the
// canvas, so a host without applyReplay can still react.

import { createEditorState, setStatus, setHint, refreshBrushButtons, setTool, undo, redo } from "./editor_state.js";
import { buildEditorDom, refresh, showBranch } from "./editor_panel.js";
import { wireOverlay, startPoll, destroyEditor, drawPreview } from "./editor_overlay.js";
import { applyEdits } from "./editor_apply.js";

export function createEditor(host) {
  if (!host || !host.canvas) throw new Error("createEditor needs a host with a map canvas");
  const s = createEditorState(host);
  buildEditorDom(s);
  wireOverlay(s);
  startPoll(s);
  s.parentReplay = s.replay();
  s.seenReplay = s.parentReplay;
  refreshBrushButtons(s);
  setTool(s, "select");
  refresh(s);
  setHint(s);
  drawPreview(s);
  const { root, toolsEl, panel } = s;
  return {
    element: root,
    rail: toolsEl,
    panel,
    setStatus: (msg) => setStatus(s, msg),
    setHintText: (msg) => { s.hint.textContent = msg || ""; },
    setTool: (next) => setTool(s, next),
    getTool: () => s.tool,
    queue: s.queue,
    undo: () => undo(s),
    redo: () => redo(s),
    applyEdits: () => applyEdits(s),
    refresh: () => {
      refresh(s);
      drawPreview(s);
    },
    setBranch(id, state) {
      if (id && (!s.parentReplay || s.parentReplay === s.replay()) && s.seenReplay && s.seenReplay !== s.replay()) {
        s.parentReplay = s.seenReplay;
      }
      s.currentBranchId = id || "";
      if (state) showBranch(s, state);
      else if (s.currentBranchId) s.branchInfo.textContent = `branch ${s.currentBranchId}`;
      refresh(s);
    },
    getBranchId: () => s.currentBranchId,
    destroy: () => destroyEditor(s),
  };
}
