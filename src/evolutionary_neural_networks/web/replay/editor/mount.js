// Wiring for the replay view (ADR 0008 section 6): builds the editor host adapter
// from the replay view's internals, so mounting the editor in bindReplay is one call:
//
//   import { mountReplayEditor } from "./editor/mount.js";
//   // inside bindReplay(detail), where els/ctx/pause/play/applyReplay are in scope:
//   const editor = mountReplayEditor({ detail, ctx, els, pause, togglePlay, setStep, applyReplay, loadData });
//
// ctx is the object bindReplay returns ({replay, step, playing, selected, name, branchId});
// els holds the replay section elements (map, agentSel, seed, mapContainer, and editorHost when the
// replay card provides one). ONE editor mounts in els.editorHost (or wraps the canvas
// when there is none): the terrain tools (tools2.js) join its rail and panel as the
// slice-2 tool set of the same editor, queue their edits in the editor's one queue,
// and apply through its one Apply. Their overlay sits in the editor's map box
// (skipCanvasWrap) and picking a tool in one tool set parks the other in its
// pass-through tool (select / rules), so the two overlays never fight over the
// pointer. The returned editor carries the terrain tools as editor.slice2, and
// editor.destroy() tears the whole editor down.
//
// Branch results load state-first (GET branch state, whose arrays carry the recording) with the branch
// and replay data endpoints as fallbacks, then switch the view via applyReplay(payload, id, id) (the
// branch recording payload has the same {meta, arrays} shape as a replay payload). When the replay
// view loads a plain (parent) replay through its own applyReplay, it clears ctx.branchId there so
// the editors branch from that replay again instead of re-running the old branch.
import { api } from "../../api.js";
import { createEditor } from "./editor.js";
import { EditQueue } from "./edits.js";
import { createSlice2Tools } from "./tools2.js";
import { benchmarksFromPageData, mountSaveAsBenchmark, runBenchmarkOf } from "./benchmark.js";

// True when an arrays object holds nested data rows, not shape numbers ([steps, agents] lists).
function hasNestedArrays(arrays) {
  if (!arrays || typeof arrays !== "object") return false;
  for (const key of ["positions", "energy", "alive", "food", "food_per_cell", "food_eaten"]) {
    const v = arrays[key];
    if (Array.isArray(v) && v.length && Array.isArray(v[0])) return true;
  }
  return false;
}

// True when an arrays object holds nested data rows, not shape numbers ([steps, agents] lists).
function hasNestedArrays(arrays) {
  if (!arrays || typeof arrays !== "object") return false;
  for (const key of ["positions", "energy", "alive", "food", "food_per_cell", "food_eaten"]) {
    const v = arrays[key];
    if (Array.isArray(v) && v.length && Array.isArray(v[0])) return true;
  }
  return false;
}

export function hostFromReplay({ detail, ctx, els, pause, togglePlay, setStep, applyReplay, loadData }) {
  const runName = (detail && detail.name) || "";
  const encRun = encodeURIComponent(runName);
  return {
    // No container: the editor wraps the replay map canvas where it sits in els.mapContainer.
    container: null,
    canvas: els.map,
    container: els.editorHost || undefined,
    getReplay: () => ctx.replay,
    getStep: () => ctx.step,
    isPlaying: () => ctx.playing,
    pause: () => pause(),
    togglePlay: () => togglePlay(),
    handlesKeys: true,
    getSelected: () => ctx.selected,
    setSelected: (a) => {
      ctx.selected = a;
      if (els.agentSel) els.agentSel.value = String(a);
    },
    runName,
    replayName: () => ctx.name || "",
    getSeed: () => {
      const fromInput = els.seed ? Number(els.seed.value) : NaN;
      if (Number.isInteger(fromInput) && fromInput >= 0) return fromInput;
      const fromMeta = ctx.replay && ctx.replay.meta ? ctx.replay.meta.seed : undefined;
      return Number.isInteger(fromMeta) ? fromMeta : 0;
    },
    getBranchId: () => (ctx.branchId || ""),
    getBranchRecord: () => ctx.branchRecord || null,
    getSavedMaps: () => ctx.savedMaps || [],
    loadData,
    loadBranchData: async (id, state) => {
      if (state && hasNestedArrays(state.arrays || state.data)) return state;
      try {
        const branchState = await api(`/api/runs/${encRun}/branches/${encodeURIComponent(id)}/state`);
        if (branchState && hasNestedArrays(branchState.arrays || branchState.data)) return branchState;
      } catch (_) { /* fall through to the data endpoints */ }
      const paths = [
        `/api/runs/${encRun}/branches/${encodeURIComponent(id)}/data`,
        `/api/runs/${encRun}/replays/${encodeURIComponent(id)}/data`,
      ];
      for (const pth of paths) {
        try {
          const payload = await api(pth);
          if (payload && typeof payload === "object" && hasNestedArrays(payload.arrays || payload.data)) return payload;
        } catch (_) { /* try the next candidate */ }
      }
      return null;
    },
    applyReplay: (payload, id) => {
      ctx.branchId = id || "";
      applyReplay(payload, id, id || undefined);
    },
    setStep,
  };
}

// One editor per replay card: the host element (or the map canvas when the card has
// no editor host) is registered while its editor lives, so a second mount attempt
// returns the existing editor instead of stacking a duplicate rail, queue, and tools.
const mountedEditors = new WeakMap();

export function mountReplayEditor(internals) {
  const { els, ctx } = internals;
  const guardEl = (els && els.editorHost) || (els && els.map) || null;
  if (guardEl && mountedEditors.has(guardEl)) return mountedEditors.get(guardEl);
  const host = hostFromReplay(internals);
  // One editor, one queue: both tool sets queue into the same EditQueue and refresh
  // each other's list/preview through onQueueChange (guarded against re-entry, since
  // each refresh notifies the other side).
  const sharedQueue = new EditQueue();
  let editor = null;
  let slice2 = null;
  let syncingQueue = false;
  const syncQueue = () => {
    if (syncingQueue || !editor || !slice2) return;
    syncingQueue = true;
    try {
      editor.refresh();
      slice2.refresh();
      slice2.drawPreview();
    } finally {
      syncingQueue = false;
    }
  };
  host.sharedQueue = sharedQueue;
  host.onQueueChange = syncQueue;
  editor = createEditor(host);
  // Terrain tools join the editor's rail and panel: skipCanvasWrap keeps their
  // overlay inside the editor's map box, and combinedApply routes their Apply
  // through the editor's one queue/apply path.
  slice2 = createSlice2Tools({
    ...host,
    skipCanvasWrap: true,
    combinedRail: editor.rail,
    combinedPanel: editor.panel,
    combinedApply: () => editor.applyEdits(),
    setCombinedStatus: (msg) => editor.setStatus(msg),
    setCombinedHint: (msg) => editor.setHintText(msg),
    onBranchCreated: async (result) => {
      if (!result || !result.id) return;
      const payload = await host.loadBranchData(result.id);
      if (payload) host.applyReplay(payload, result.id);
    },
  });
  // Park the terrain tools in their pass-through tool until the user picks one, so
  // the slice-1 editor (select) and the replay map keep their pointer behaviour.
  slice2.setTool("rules");
  const hostEl = (els.editorHost) || (editor.element && editor.element.parentNode);
  if (hostEl && typeof hostEl.addEventListener === "function") {
    hostEl.addEventListener("click", (ev) => {
      const btn = ev.target && ev.target.closest ? ev.target.closest("button[data-tool]") : null;
      if (!btn) return;
      if (btn.classList.contains("editor2-tool")) editor.setTool("select");
      else slice2.setTool("rules");
    });
  }
  editor.slice2 = slice2;
  const destroyEditor = editor.destroy;
  editor.destroy = () => {
    slice2.destroy();
    destroyEditor();
    if (guardEl) {
      mountedEditors.delete(guardEl);
      if (guardEl.dataset) delete guardEl.dataset.mountedEditor;
    }
  };
  if (guardEl) {
    mountedEditors.set(guardEl, editor);
    if (guardEl.dataset) guardEl.dataset.mountedEditor = "1";
  }
  void ctx;
  // Save as benchmark (ADR 0008, section 6): mount the panel in the editor panel area, below the
  // seeded panel sections. The base choices come from the es benchmark field of the /api/options
  // schema in page state when available, else from the caller's passthrough options.
  const benchOpts = internals.benchmarkOptions || internals.saveAsBenchmark || {};
  const fromSchema = benchmarksFromPageData();
  const benchmarks = fromSchema.length ? fromSchema : (benchOpts.benchmarks ?? internals.benchmarks);
  // Base preselect: the run's own benchmark (detail.config.args.benchmark), so a recruit-v1 run
  // does not default to the first choice (coop-v1). The replay meta is the fallback spelling.
  const runBenchmark = runBenchmarkOf(internals.detail) || runBenchmarkOf(ctx?.replay?.meta);
  const panelHost = editor.element?.querySelector?.(".editor-panel") || editor.element;
  // Idempotent panel mount (inherits the PR7 double-editor blocker): when the shared editor host
  // already holds a benchmark panel, skip instead of mounting a second Save as benchmark form.
  const sharedHost = els.editorHost || panelHost;
  if (panelHost && sharedHost && !sharedHost.querySelector(".benchmark-panel")) {
    const container = document.createElement("div");
    container.className = "benchmark-panel-host";
    panelHost.append(container);
    editor.benchmarkPanel = mountSaveAsBenchmark(container, {
      ...benchOpts,
      benchmarks,
      sourceMap: benchOpts.sourceMap ?? internals.sourceMap,
      terrain: benchOpts.terrain ?? internals.terrain,
      rules: benchOpts.rules ?? internals.rules,
      baseRules: benchOpts.baseRules ?? internals.baseRules,
      name: benchOpts.name ?? internals.benchmarkName,
      base: benchOpts.base ?? internals.benchmarkBase ?? (runBenchmark || undefined),
      runBenchmark: benchOpts.runBenchmark ?? runBenchmark,
      detail: benchOpts.detail ?? internals.detail,
      onSaved: benchOpts.onSaved ?? internals.onBenchmarkSaved,
    });
  }  return editor;
}
