// Wiring for the replay view (ADR 0008 section 6, slice 1): builds the editor host adapter
// from the replay view's internals, so mounting the editor in bindReplay is one call:
//
//   import { mountReplayEditor } from "./editor/mount.js";
//   // inside bindReplay(detail), where els/ctx/pause/play/applyReplay are in scope:
//   const editor = mountReplayEditor({ detail, ctx, els, pause, togglePlay, setStep, applyReplay, loadData });
//
// ctx is the object bindReplay returns ({replay, step, playing, selected, name, branchId});
// els holds the replay section elements, including mapContainer (the canvas column).
// The editor mounts over the same map canvas: container stays null, so createEditor wraps
// the canvas in place inside mapContainer with the rail column to its left. Branch results
// load state-first (GET branch state, whose arrays carry the recording) with the branch and
// replay data endpoints as fallbacks, then switch the view via applyReplay.
import { api } from "../../api.js";
import { createEditor } from "./editor.js";
import { benchmarksFromPageData, mountSaveAsBenchmark } from "./benchmark.js";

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
      for (const p of paths) {
        try {
          const payload = await api(p);
          if (payload && hasNestedArrays(payload.arrays || payload.data)) return payload;
        } catch (_) { /* try the next candidate */ }
      }
      return null;
    },
    applyReplay: (payload, id) => {
      ctx.branchId = id || "";
      applyReplay(payload, id);
    },
    setStep,
  };
}

export function mountReplayEditor(internals) {
  const editor = createEditor(hostFromReplay(internals));
  // Save as benchmark (ADR 0008, section 6): mount the panel in the editor panel area, below the
  // seeded panel sections. The base choices come from the es benchmark field of the /api/options
  // schema in page state when available, else from the caller's passthrough options.
  const benchOpts = internals.benchmarkOptions || internals.saveAsBenchmark || {};
  const fromSchema = benchmarksFromPageData();
  const benchmarks = fromSchema.length ? fromSchema : (benchOpts.benchmarks ?? internals.benchmarks);
  const panelHost = editor.element?.querySelector?.(".editor-panel") || editor.element;
  if (panelHost) {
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
      base: benchOpts.base ?? internals.benchmarkBase,
      onSaved: benchOpts.onSaved ?? internals.onBenchmarkSaved,
    });
  }
  return editor;
}

// Integration note: when the replay view loads a plain (parent) replay through its own
// applyReplay, clear ctx.branchId there so the editor branches from that replay again
// instead of re-running the old branch. The editor apply flow sets it (see above).
